"""Multi-modal JOINT motion predictor: the stochastic layer the design was missing.

The Stage-3 predictor emits one deterministic future per actor, so the world model
imagines exactly one world and the planner scores against it. That single world is
what let the earlier planner get exploited: with nothing to disagree with, the
lowest-cost candidate is whatever the one prediction happens to favour.

This module puts the stochasticity where it is cheap and where the world model
demonstrably uses it. Sampling in 256-channel BEV feature space (the FlowWM
attempt, `fm_wm_v7`) left the conditioning inert -- samples ignored the plan and
absolute quality was half the deterministic model. Trajectories are (A, 8, 2):
three orders of magnitude smaller, and the world model's own ablation says it
leans on them hard (IoU 0.499 conditioned vs 0.374 without). Sample there, roll
the existing world model once per sample, and K worlds fall out.

SCENE-level modes, not per-actor. Independent per-agent sampling would produce
physically incoherent scenes -- two cars taking the same gap -- and the whole point
of a joint model is that the futures agree with each other. Each mode k is a
learned scene latent that every actor decodes from, so mode k is one coherent
"this is how this scene goes".

Training is winner-take-all on the joint set: only the mode closest to the
realised future is regressed, so the others stay free to cover the alternatives
instead of all collapsing onto the mean. A separate head scores the modes, trained
by cross-entropy against which one won.
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_world.motion_v6 import MotionPredictorV6

__all__ = ["MotionMMV8", "wta_loss"]


class MotionMMV8(MotionPredictorV6):
    """``MotionPredictorV6`` with K scene-level modes and a mode-probability head."""

    def __init__(self, *a, n_modes: int = 8, **kw):
        super().__init__(*a, **kw)
        h = self.hidden
        self.n_modes = n_modes
        # one learned latent per mode; broadcast to every actor so a mode is a
        # property of the SCENE, not of an individual agent
        self.mode_emb = nn.Embedding(n_modes, h)
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(),
                                  nn.Linear(h, self.traj_len * 2))
        nn.init.normal_(self.head[-1].weight, std=1e-2)
        nn.init.zeros_(self.head[-1].bias)
        # mode score is read off the EGO's token (actor 0): which way the scene
        # goes is a scene-level question, and the ego row sees every neighbour
        self.mode_head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(),
                                       nn.Linear(h, 1))

    def forward(self, *a, **kw):
        """-> traj (B, K, A, T, 2) in each actor's own frame, logits (B, K)."""
        feat = self._trunk(*a, **kw)                        # (B, A, H)
        B, A, H = feat.shape
        m = self.mode_emb.weight[None, :, None, :]          # (1,K,1,H)
        x = self.out_norm(feat[:, None] + m)                # (B,K,A,H)
        traj = self.head(x).reshape(B, self.n_modes, A, self.traj_len, 2).cumsum(-2)
        logits = self.mode_head(x[:, :, 0]).squeeze(-1)      # (B,K) from the ego row
        return traj, logits


def wta_loss(traj, logits, gt, mask, actor_mask):
    """Winner-take-all over SCENE modes + cross-entropy on which mode won.

    ``traj`` (B,K,A,T,2); ``gt`` (B,A,T,2); ``mask`` (B,A,T); ``actor_mask`` (B,A).
    The winner is chosen by the JOINT error over all valid actors, so a mode is
    rewarded for getting the whole scene right rather than one lucky agent.
    """
    w = (mask * actor_mask[..., None]).unsqueeze(1)                     # (B,1,A,T)
    err = ((traj - gt.unsqueeze(1)).norm(dim=-1) * w).sum((2, 3)) / \
        w.sum((2, 3)).clamp_min(1.0)                                    # (B,K)
    win = err.argmin(1)                                                 # (B,)
    reg = err.gather(1, win[:, None]).mean()
    cls = F.cross_entropy(logits, win)
    return reg + 0.5 * cls, dict(reg=float(reg), cls=float(cls),
                                 minADE=float(err.min(1).values.mean()),
                                 meanADE=float(err.mean()))
