"""Deterministic joint motion predictor for Stage 3 (design Sec. 6, 13 Stage 3, 23 Priority 3).

Predicts every focal actor's future trajectory in its OWN canonical frame from
strictly past/present information: the actor-canonical local BEV, 1 s of history,
the current own-frame velocity, class/role, and cross-actor context. This is the
oracle-stage stand-in for the E2E motion head -- its predictions replace the GT
trajectories that conditioned the Stage-2 world model, so the design's Priority-3
question ("how much of the WM's value survives predicted conditioning, and does
scheduled conditioning close the gap?") becomes measurable without VAD wiring.

Deterministic single mode by design (Sec. 14: "one deterministic or best-mode
trajectory per actor ... multimodality intentionally excluded from v1").
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from typing import Optional

import torch
import torch.nn as nn

from agent_world.world_model_v3 import LocalEncoder, TrajEncoder, _Block, metric_pe


def _meshgrid_ij(a, b):
    """torch.meshgrid with 'ij' indexing, portable across torch versions.

    torch 1.9 (the mmdet env, where the image backbone lives) has no ``indexing``
    kwarg but already defaults to 'ij'; torch 2.x warns unless it is passed.
    """
    try:
        return torch.meshgrid(a, b, indexing="ij")
    except TypeError:
        return torch.meshgrid(a, b)


__all__ = ["MotionPredictorV6"]


class MotionPredictorV6(nn.Module):
    def __init__(self, in_channels: int = 8, hidden: int = 192, n_layers: int = 2,
                 n_heads: int = 6, traj_len: int = 8, hist_len: int = 2,
                 num_classes: int = 3, relation_dim: int = 10, enc_stride: int = 8):
        super().__init__()
        self.hidden = hidden
        self.traj_len = traj_len
        self.encoder = LocalEncoder(in_channels, hidden, stride=enc_stride)
        self.pool_q = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.pool = nn.MultiheadAttention(hidden, n_heads, batch_first=True)
        self.hist_enc = TrajEncoder(hist_len, hidden)
        # own-frame state: [speed, vx, vy, l, w, hist_valid]
        self.state_mlp = nn.Sequential(nn.Linear(6, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)
        self.rel_proj = nn.Linear(relation_dim, hidden)
        self.pe_proj = nn.Linear(hidden, hidden)
        self.mem_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList([_Block(hidden, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        # per-step displacement deltas; cumsum keeps late steps conditioned on early ones
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, traj_len * 2))
        nn.init.normal_(self.head[-1].weight, std=1e-2)
        nn.init.zeros_(self.head[-1].bias)

    def token_centres(self, grid_hw, src_range, device):
        h, w = grid_hw
        x0, x1, y0, y1 = src_range
        xs = torch.linspace(x0, x1, w + 1, device=device)[:-1] + (x1 - x0) / (2 * w)
        ys = torch.linspace(y0, y1, h + 1, device=device)[:-1] + (y1 - y0) / (2 * h)
        gy, gx = _meshgrid_ij(ys, xs)
        return torch.stack([gx, gy], -1).reshape(-1, 2)

    def forward(self,
                local_bev: torch.Tensor,            # (B, A, C, H, W)
                hist_traj: torch.Tensor,            # (B, A, Th, 2) own frame
                hist_mask: torch.Tensor,            # (B, A, Th)
                state_own: torch.Tensor,            # (B, A, 6)
                class_ids: torch.Tensor,            # (B, A)
                role_ids: torch.Tensor,             # (B, A)
                neighbor_pos: torch.Tensor,         # (B, A, A, 2)
                relation_feats: torch.Tensor,       # (B, A, A, rel)
                src_range,
                actor_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self._trunk(local_bev, hist_traj, hist_mask, state_own, class_ids,
                           role_ids, neighbor_pos, relation_feats, src_range,
                           actor_mask)                                    # (B,A,H)
        b, a = class_ids.shape
        deltas = self.head(self.out_norm(feat)).reshape(b, a, self.traj_len, 2)
        return torch.cumsum(deltas, dim=2)                                # own-frame positions

    def _trunk(self, local_bev, hist_traj, hist_mask, state_own, class_ids,
               role_ids, neighbor_pos, relation_feats, src_range, actor_mask=None):
        """Everything up to the output head -> (B, A, hidden).

        Split out so the multi-modal head (`motion_mm_v8`) can reuse the identical
        trunk and differ only in how many futures it decodes from it."""
        b, a = class_ids.shape
        ba = b * a
        dev = local_bev.device

        tok, grid_hw = self.encoder(local_bev.flatten(0, 1))              # (BA,K,H)
        pe_t = self.pe_proj(metric_pe(self.token_centres(grid_hw, src_range, dev), self.hidden))
        pooled = self.pool(self.pool_q.expand(ba, 1, self.hidden), tok + pe_t[None],
                           tok, need_weights=False)[0][:, 0]              # (BA,H)

        feat = (pooled.reshape(b, a, self.hidden)
                + self.hist_enc(hist_traj, hist_mask)
                + self.state_mlp(state_own)
                + self.class_emb(class_ids) + self.role_emb(role_ids))    # (B,A,H)

        mem = self.mem_norm(feat[:, None, :, :]
                            + self.pe_proj(metric_pe(neighbor_pos, self.hidden))
                            + self.rel_proj(relation_feats))              # (B,A,A,H)
        mem = mem.reshape(ba, a, self.hidden)
        cond = (self.class_emb(class_ids) + self.role_emb(role_ids)).reshape(ba, self.hidden)

        kpm = None
        if actor_mask is not None:
            kpm = (~actor_mask[:, None, :].expand(b, a, a).bool()).reshape(ba, a).clone()
            kpm[kpm.all(dim=1), 0] = False
        x = feat.reshape(ba, 1, self.hidden)
        for blk in self.blocks:
            x = blk(x, mem, cond, key_padding_mask=kpm)
        return x[:, 0].reshape(b, a, self.hidden)
