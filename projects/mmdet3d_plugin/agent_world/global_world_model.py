"""Joint global-BEV world model baseline (design ablation A2, Q3).

Predicts the future GLOBAL ego-centric BEV latent conditioned on all agent
trajectories -- the "joint global BEV WM" -- as the counterpart to the
agent-centric local WM (A3). Both are evaluated at the focal actors' future
locations and normalized by their own static-copy baseline, so the comparison
(agent-centric canonicalization vs global ego-centric prediction) is fair
despite the different token spaces (design 16.3 controlled variants).
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["GlobalPatchTeacher", "JointGlobalWorldModel"]


class GlobalPatchTeacher(nn.Module):
    """Frozen patch embedding of a global BEV into a G×G token grid."""

    def __init__(self, in_channels: int, hidden: int, bev_hw, grid=(10, 10)):
        super().__init__()
        H, W = bev_hw
        self.grid = grid
        ph, pw = H // grid[0], W // grid[1]
        self.patch = nn.Conv2d(in_channels, hidden, kernel_size=(ph, pw), stride=(ph, pw))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, bev):                       # (B, C, H, W) -> (B, G0*G1, hidden)
        z = self.patch(bev)                        # (B, hidden, G0, G1)
        return z.flatten(2).transpose(1, 2)


def pos_to_patch_index(pos_xy, bev_range, grid):
    """Map metric (x,y) positions (N,2) to flat patch indices (N,) in a G×G grid."""
    x_min, x_max, y_min, y_max = bev_range
    g0, g1 = grid
    col = ((pos_xy[:, 0] - x_min) / (x_max - x_min) * g1).long().clamp(0, g1 - 1)
    row = ((pos_xy[:, 1] - y_min) / (y_max - y_min) * g0).long().clamp(0, g0 - 1)
    return row * g1 + col


class JointGlobalWorldModel(nn.Module):
    def __init__(self, hidden: int = 128, grid=(10, 10), n_layers: int = 3,
                 n_heads: int = 4, traj_len: int = 6, num_classes: int = 3):
        super().__init__()
        self.grid = grid
        ntok = grid[0] * grid[1]
        self.grid_pos = nn.Parameter(torch.randn(1, ntok, hidden) * 0.02)
        # agent conditioning tokens: [pos(2), traj(2T), class-emb]
        self.agent_mlp = nn.Sequential(
            nn.Linear(2 + traj_len * 2, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden))
        self.class_emb = nn.Embedding(num_classes, hidden)
        dec = nn.TransformerDecoderLayer(hidden, n_heads, hidden * 2, dropout=0.0, batch_first=True)
        self.transition = nn.TransformerDecoder(dec, n_layers)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, hidden))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def forward(self, global_tokens, agent_pos, agent_traj, agent_cls):
        """global_tokens: (G, hidden) from GlobalPatchTeacher(B_t).
        agent_pos: (N,2) ego(t) positions; agent_traj: (N,T,2); agent_cls: (N,).
        Returns predicted future global tokens (G, hidden) [residual]."""
        gt = global_tokens[None] + self.grid_pos                       # (1,G,hidden)
        a = self.agent_mlp(torch.cat([agent_pos, agent_traj.flatten(1)], dim=-1))
        a = a + self.class_emb(agent_cls)                              # (N,hidden)
        h = self.transition(gt, a[None])                              # (1,G,hidden)
        return (global_tokens[None] + self.head(h))[0]                # (G,hidden)
