"""Agent-centric world model v2 -- strong trajectory injection (Exp D).

Fixes the v1 failure mode (trajectory ignored: the condition was added ONCE before
a self-attention backbone and was easy to drop). v2 instead:

  * keeps ACTOR-WISE trajectory token identity -- each neighbour j is one memory
    token for focal i: E_tau(tau_j^(i)) + rel_proj(r_ij) + class(j)  (no pooling);
  * injects trajectory at EVERY block via cross-attention (local tokens attend to
    the trajectory memory) AND FiLM / conditional modulation from the focal's own
    trajectory + class + role;
  * predicts a residual future (design 11.3) with optional class adapter.

This makes the trajectory a first-class, hard-to-ignore conditioning signal, so
the correct-vs-shuffled diagnostic can actually bite.
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

__all__ = ["AgentCentricWorldModelV2"]


class _FiLM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.to_gb = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.to_gb.weight); nn.init.zeros_(self.to_gb.bias)

    def forward(self, x, cond):                     # x:(N,K,H) cond:(N,H)
        g, b = self.to_gb(cond).chunk(2, dim=-1)
        return x * (1 + g[:, None, :]) + b[:, None, :]


class _Block(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.film = _FiLM(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.ReLU(inplace=True),
                                 nn.Linear(hidden * 2, hidden))
        self.n1 = nn.LayerNorm(hidden); self.n2 = nn.LayerNorm(hidden)
        self.n3 = nn.LayerNorm(hidden); self.n4 = nn.LayerNorm(hidden)

    def forward(self, x, mem, cond, key_padding_mask=None):
        x = x + self.self_attn(self.n1(x), self.n1(x), self.n1(x))[0]
        xq = self.n2(x)
        x = x + self.cross_attn(xq, mem, mem, key_padding_mask=key_padding_mask)[0]
        x = self.film(self.n3(x), cond)
        x = x + self.ffn(self.n4(x))
        return x


class _ClassAdapter(nn.Module):
    def __init__(self, hidden, num_classes, bottleneck=64):
        super().__init__()
        self.down = nn.Embedding(num_classes, hidden * bottleneck)
        self.up = nn.Embedding(num_classes, bottleneck * hidden)
        self.act = nn.ReLU(inplace=True)
        self.hidden, self.bottleneck = hidden, bottleneck
        nn.init.zeros_(self.up.weight)

    def forward(self, x, cls):
        N, K, H = x.shape
        Wd = self.down(cls).view(N, H, self.bottleneck)
        Wu = self.up(cls).view(N, self.bottleneck, H)
        return x + torch.bmm(self.act(torch.bmm(x, Wd)), Wu)


class AgentCentricWorldModelV2(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 128, n_tokens: int = 48,
                 n_layers: int = 3, n_heads: int = 4, horizons: Sequence[int] = (2, 4, 6),
                 num_classes: int = 3, traj_len: int = 6, relation_dim: int = 10,
                 use_class_adapter: bool = True, detach_traj_cond: bool = False):
        super().__init__()
        self.horizons = tuple(horizons)
        self.use_class_adapter = use_class_adapter
        # Gradient coupling of the ACTION condition (cf. LAW fix_detach_wm_waypoint).
        # With GT trajectories (oracle) this is a no-op. Once tau comes from a
        # motion/planner head (design Stage 3 / VAD wiring), leaving it False lets the
        # world-model reconstruction loss backprop into the motion head, training it to
        # emit trajectories that are EASY TO PREDICT rather than accurate. Set True
        # there; the trajectory's own L1 supervision must use the ATTACHED tensor.
        self.detach_traj_cond = detach_traj_cond
        self.traj_encoder = nn.Sequential(
            nn.Linear(traj_len * 2, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.rel_proj = nn.Linear(relation_dim, hidden)
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)
        self.self_token = nn.Parameter(torch.zeros(1, 1, hidden))  # marks the ego/self memory slot
        # SPATIAL GROUNDING of the query tokens. The frozen patch teacher encodes only
        # patch CONTENT, so without this a query token does not know WHERE it is, while
        # the memory token for agent j carries j's position (rel_proj(dx,dy)). Cross-
        # attention then cannot answer "is agent j in MY cell?", making the
        # cell->agent->tau_j routing structurally unlearnable -- measured as exactly zero
        # sensitivity to neighbour trajectories. Added to the INPUT path only; the
        # residual base stays the raw teacher tokens so the target space is unchanged.
        self.tok_pos = nn.Parameter(torch.randn(1, n_tokens, hidden) * 0.02)
        self.blocks = nn.ModuleList([_Block(hidden, n_heads) for _ in range(n_layers)])
        self.class_adapter = _ClassAdapter(hidden, num_classes)
        self.horizon_heads = nn.ModuleDict({
            str(h): nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, hidden)) for h in self.horizons})
        for head in self.horizon_heads.values():
            nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)

    def forward(self, tokens: torch.Tensor,          # (N,K,H) teacher tokens of U_{i,t}
                self_traj: torch.Tensor,             # (N,T,2)
                neighbor_traj: torch.Tensor,         # (N,N,T,2) tau_j^(i)
                class_ids: torch.Tensor,             # (N,)
                relation_feats: torch.Tensor,        # (N,N,rel)
                role_ids: torch.Tensor = None,
                interaction_mask: torch.Tensor = None) -> Dict:
        N, K, H = tokens.shape
        if self.detach_traj_cond:            # cut recon-grad leak into the motion head
            self_traj = self_traj.detach()
            neighbor_traj = neighbor_traj.detach()
        cls_emb = self.class_emb(class_ids)
        if role_ids is None:
            role_ids = torch.zeros(N, dtype=torch.long, device=tokens.device)
        role = self.role_emb(role_ids)

        # actor-wise trajectory memory: token (i,j) = traj(j in i) + rel_ij + class(j)
        traj_mem = (self.traj_encoder(neighbor_traj.reshape(N, N, -1))
                    + self.rel_proj(relation_feats)
                    + cls_emb[None, :, :])                    # (N,N,H)
        # mark the self slot (j==i) so the model can tell "my own plan" apart
        eye = torch.eye(N, device=tokens.device, dtype=torch.bool)
        traj_mem = traj_mem + eye[:, :, None].float() * self.self_token

        cond = self.traj_encoder(self_traj.reshape(N, -1)) + cls_emb + role   # (N,H) FiLM cond
        kpm = None
        if interaction_mask is not None:
            kpm = ~interaction_mask.bool()                    # (N,N) True=ignore

        x = tokens + self.tok_pos          # give each BEV cell its spatial identity
        for blk in self.blocks:
            x = blk(x, traj_mem, cond, key_padding_mask=kpm)
        if self.use_class_adapter:
            x = self.class_adapter(x, class_ids)
        out = {h: tokens + self.horizon_heads[str(h)](x) for h in self.horizons}
        return out
