"""Shared Agent-Centric BEV World Model (design Sections 9, 12.5-12.6).

The transition applies ONE shared interaction backbone to every actor's canonical
local BEV latent, conditioned on the actor's own future motion and the relative
motion / relation of all other actors, then a lightweight class-conditioned
adapter specializes the per-class dynamics:

    H_i           = W_shared(U_i, E_tau(tau_i^(i)), C_i)
    U_hat_{i,t+h} = A_{c_i}(H_i)                         # per horizon head

This module is BEV-source-agnostic: it consumes already-cropped canonical local
BEV tensors ``U_i`` (from :func:`geometry.crop_warp_local_bev`, fed either a
GT-rasterized oracle BEV or a learned VAD BEV) and predicts future local latents.
It also exposes :meth:`tokenize` so future target crops can be embedded with the
same (optionally EMA) encoder for the feature-regression loss.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TokenLearner", "AgentCentricWorldModel", "awm_loss"]


class TokenLearner(nn.Module):
    """Conv stem + content-adaptive spatial pooling into ``n_tokens`` tokens.

    (design Section 7.4: "Convolutional downsampling / TokenLearner or pooling /
    Final tokens: 8-32 tokens per actor".)
    """

    def __init__(self, in_channels: int, hidden: int, n_tokens: int = 16):
        super().__init__()
        # +2 CoordConv channels so tokens stay spatially grounded (a motion model
        # must know WHERE features are); each token also carries its pooled location.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, hidden, 3, stride=2, padding=1),
            nn.GroupNorm(8, hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1),
            nn.GroupNorm(8, hidden), nn.ReLU(inplace=True),
        )
        self.token_maps = nn.Conv2d(hidden, n_tokens, 1)
        self.pos_mlp = nn.Linear(2, hidden)
        self.n_tokens = n_tokens
        self.hidden = hidden

    @staticmethod
    def _coord_channels(x):
        N, _, H, W = x.shape
        ys = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(N, 1, H, W)
        xs = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(N, 1, H, W)
        return torch.cat([xs, ys], dim=1)

    def forward(self, local_bev: torch.Tensor) -> torch.Tensor:
        # local_bev: (N, C, H, W) -> tokens (N, n_tokens, hidden)
        coords_in = self._coord_channels(local_bev)
        feat = self.stem(torch.cat([local_bev, coords_in], dim=1))   # (N, hidden, h, w)
        maps = self.token_maps(feat)                          # (N, n_tokens, h, w)
        N, K, h, w = maps.shape
        attn = torch.softmax(maps.flatten(2), dim=-1)         # (N, K, h*w)
        flat = feat.flatten(2).transpose(1, 2)                # (N, h*w, hidden)
        tokens = torch.bmm(attn, flat)                        # (N, K, hidden)
        # pooled location per token (grounds each token in space)
        coord_grid = self._coord_channels(feat)[:, :, :, :].flatten(2).transpose(1, 2)  # (N,h*w,2)
        tok_xy = torch.bmm(attn, coord_grid)                  # (N, K, 2)
        return tokens + self.pos_mlp(tok_xy)


class _ClassAdapter(nn.Module):
    """Per-class bottleneck adapter with residual (design 9.3 class adapter)."""

    def __init__(self, hidden: int, num_classes: int, bottleneck: int = 64):
        super().__init__()
        self.down = nn.Embedding(num_classes, hidden * bottleneck)
        self.up = nn.Embedding(num_classes, bottleneck * hidden)
        self.act = nn.ReLU(inplace=True)
        self.hidden, self.bottleneck = hidden, bottleneck
        nn.init.zeros_(self.up.weight)  # start as identity (residual only)

    def forward(self, x: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        # x: (N, K, hidden), class_ids: (N,)
        N, K, H = x.shape
        Wd = self.down(class_ids).view(N, H, self.bottleneck)
        Wu = self.up(class_ids).view(N, self.bottleneck, H)
        z = self.act(torch.bmm(x, Wd))                        # (N, K, bottleneck)
        return x + torch.bmm(z, Wu)                           # residual


class AgentCentricWorldModel(nn.Module):
    def __init__(self,
                 in_channels: int,
                 hidden: int = 256,
                 n_tokens: int = 16,
                 n_interaction_layers: int = 3,
                 n_heads: int = 8,
                 horizons: Sequence[int] = (2, 4, 6),
                 num_classes: int = 3,
                 traj_len: int = 6,
                 relation_dim: int = 10,
                 use_class_adapter: bool = True):
        super().__init__()
        self.horizons = tuple(horizons)
        self.n_tokens = n_tokens
        self.hidden = hidden
        self.use_class_adapter = use_class_adapter

        self.tokenizer = TokenLearner(in_channels, hidden, n_tokens)

        # self trajectory embedding E_tau(tau_i^(i))  (design Section 8/9.1)
        self.traj_encoder = nn.Sequential(
            nn.Linear(traj_len * 2, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
        )
        # class + role tokens (design Section 4.2)
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)  # 0=surrounding, 1=ego

        # cross-actor interaction -> C_i (design Section 8 InteractionAttn)
        self.rel_proj = nn.Linear(relation_dim, hidden)
        self.inter_attn = nn.MultiheadAttention(hidden, n_heads, batch_first=True)

        # shared per-actor transition backbone (design 9.2)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 2,
            dropout=0.0, batch_first=True)
        self.backbone = nn.TransformerEncoder(enc_layer, n_interaction_layers)

        # class-conditioned dynamics adapter (design 9.3)
        self.class_adapter = _ClassAdapter(hidden, num_classes)

        # parallel multi-horizon heads (design 18.6). Each predicts a RESIDUAL delta
        # from the input tokens (design 11.3: residual refinement for stability), so
        # "static-copy" is the zero-init default and only the motion must be learned.
        self.horizon_heads = nn.ModuleDict({
            str(h): nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                nn.Linear(hidden, hidden))
            for h in self.horizons
        })
        for head in self.horizon_heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def tokenize(self, local_bev: torch.Tensor) -> torch.Tensor:
        """Embed a local BEV crop into tokens (used for both input and targets)."""
        return self.tokenizer(local_bev)

    def interaction_context(self, actor_emb, neighbor_traj_emb, relation_feats, interaction_mask=None):
        """C_i via masked cross-attention over other actors (design Section 8).

        Keys/values fuse, for each ordered pair (i, j): neighbour j's embedding,
        j's future TRAJECTORY expressed in i's frame, and the pairwise relation
        r_ij -- so the focal's local-world evolution can depend on where the
        neighbours actually go (this is what the shuffle test perturbs).
        """
        N = actor_emb.shape[0]
        rel = self.rel_proj(relation_feats)                   # (N, N, hidden)
        kv = actor_emb[None, :, :] + rel + neighbor_traj_emb  # (N, N, hidden)
        q = actor_emb[:, None, :]                             # (N, 1, hidden)
        attn_mask = None
        if interaction_mask is not None:
            # MultiheadAttention: True = disallow attend
            attn_mask = ~interaction_mask.bool()
            attn_mask = attn_mask[:, None, :].expand(N, 1, N).reshape(N, 1, N)
            attn_mask = attn_mask.repeat_interleave(self.inter_attn.num_heads, dim=0)
            attn_mask = attn_mask.reshape(N * self.inter_attn.num_heads, 1, N)
        C, _ = self.inter_attn(q, kv, kv, attn_mask=attn_mask)  # (N,1,hidden)
        return C.squeeze(1)                                     # (N, hidden)

    def forward(self,
                local_bev: torch.Tensor,          # (N, C, H, W) U_{i,t}
                self_traj: torch.Tensor,          # (N, T, 2) tau_i^(i) in own frame
                class_ids: torch.Tensor,          # (N,)
                relation_feats: torch.Tensor,     # (N, N, relation_dim)
                neighbor_traj: torch.Tensor = None,  # (N, N, T, 2) tau_j^(i): j's traj in i's frame
                role_ids: torch.Tensor = None,    # (N,) 1 for ego
                interaction_mask: torch.Tensor = None,
                tokens: torch.Tensor = None,      # optional precomputed U tokens
                ) -> Dict:
        N = local_bev.shape[0]
        if tokens is None:
            tokens = self.tokenize(local_bev)                 # (N, K, hidden)

        traj_emb = self.traj_encoder(self_traj.reshape(N, -1))  # (N, hidden)
        if neighbor_traj is None:  # fall back to self-only (no cross-actor motion)
            neighbor_traj = self_traj[None].expand(N, N, *self_traj.shape[1:])
        neighbor_traj_emb = self.traj_encoder(neighbor_traj.reshape(N, N, -1))  # (N,N,hidden)
        cls_emb = self.class_emb(class_ids)                     # (N, hidden)
        if role_ids is None:
            role_ids = torch.zeros(N, dtype=torch.long, device=local_bev.device)
        role = self.role_emb(role_ids)

        actor_emb = tokens.mean(dim=1) + traj_emb + cls_emb + role   # (N, hidden)
        C = self.interaction_context(actor_emb, neighbor_traj_emb, relation_feats, interaction_mask)

        # inject conditioning into every token (FiLM-like additive), run backbone
        cond = (traj_emb + cls_emb + role + C)[:, None, :]     # (N,1,hidden)
        h = self.backbone(tokens + cond)                       # (N, K, hidden)
        if self.use_class_adapter:                             # A5 vs A4 (fully shared)
            h = self.class_adapter(h, class_ids)               # class-conditioned

        # residual prediction: future tokens = input tokens + learned delta
        out = {h_: tokens + self.horizon_heads[str(h_)](h) for h_ in self.horizons}
        out["_input_tokens"] = tokens                          # for static-copy baseline
        return out


def awm_loss(pred_tokens: torch.Tensor,
             target_tokens: torch.Tensor,
             valid_mask: torch.Tensor = None,
             dyn_weight: torch.Tensor = None,
             cos_weight: float = 1.0) -> torch.Tensor:
    """Masked normalized-MSE + cosine feature loss (design 12.5, 12.6).

    pred/target: (N, K, hidden). valid_mask: (N,) or (N,K). dyn_weight: (N,) or (N,K)
    per-token weight (design 12.6 dynamic-region weighting). target is treated as a
    fixed teacher (caller applies stop-grad).
    """
    target = target_tokens.detach()
    # normalize features (design "normalized MSE + cosine")
    p = F.normalize(pred_tokens, dim=-1)
    t = F.normalize(target, dim=-1)
    mse = ((p - t) ** 2).mean(dim=-1)                          # (N, K)
    cos = 1.0 - (p * t).sum(dim=-1)                            # (N, K)
    per_tok = mse + cos_weight * cos                           # (N, K)

    w = torch.ones_like(per_tok)
    if dyn_weight is not None:
        w = w * (dyn_weight if dyn_weight.dim() == 2 else dyn_weight[:, None])
    if valid_mask is not None:
        m = (valid_mask if valid_mask.dim() == 2 else valid_mask[:, None]).float()
        w = w * m
    denom = w.sum().clamp_min(1.0)
    return (per_tok * w).sum() / denom
