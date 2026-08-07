"""Stochastic agent-centric world model via feature-space flow matching (v7).

FlowWM (Porcher & Carion, arXiv:2606.29059) transplanted onto our setting: the
frozen feature space is the FROZEN VAD BEV (their DINOv3), the context is the
actor-canonical current crop plus the space-time trajectory memory of v3, and
the target x1 is the future crop of the frozen features at the actor's future
pose. Their three critical ingredients are kept:

  * flow matching in the pretrained feature space: x_tau = (1-tau) x0 + tau x1,
    u* = x1 - x0, MSE on u_theta;
  * the high-dim necessities: timestep-shift sampling tau' = a*tau/(1+(a-1)tau)
    (a ~ 15), QK-normalised attention (our _Block has pre-LN; we add token-space
    standardisation of the targets);
  * the differentiable one-step projection x1_hat(tau) = x_tau + (1-tau) u_theta,
    through which our OCCUPANCY decoder is trained against GT future rasters --
    the task-driven grounding (their frozen detector's role).

Where the entropy lives (our Stage-2 finding: with FULL joint plans the
transition is ~deterministic, 97% headroom recovered): the conditioning ladder
is a first-class training-time switch --

    cond_mode 'joint' : all plans given  -> sanity arm, should collapse to det.
    cond_mode 'ego'   : ego plan only    -> neighbour INTENT is the entropy
                        (design Sec. 6: surrounding agents use inferred intent).
    cond_mode 'none'  : no plans         -> full scene stochasticity.

Dropped plans are marked with a learned [DROPPED] embedding, never zero-filled:
Stage-3 finding F2 showed training on corrupted VALUES teaches distrust of the
conditioning; an explicit absence token does not.

Samples are consumed the way Stage-4 (F3/F4) prescribes: not by a refiner but by
risk-aware candidate scoring -- Cost(tau_cand) = E_k or CVaR_k over N imagined
futures (design Sec. 14's planned extension, exactly).
"""

from __future__ import annotations

import math

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_world.world_model_v3 import (


    LocalEncoder, SpaceTimeMemory, TrajEncoder, _Block, _Decoder, metric_pe,
)

def _meshgrid_ij(a, b):
    """torch.meshgrid with 'ij' indexing, portable across torch versions.

    torch 1.9 (the mmdet env, where the image backbone lives) has no ``indexing``
    kwarg but already defaults to 'ij'; torch 2.x warns unless it is passed.
    """
    try:
        return torch.meshgrid(a, b, indexing="ij")
    except TypeError:
        return torch.meshgrid(a, b)


__all__ = ["FMWorldModel", "fm_timestep_shift", "euler_sample"]


def fm_timestep_shift(u: torch.Tensor, alpha: float = 15.0) -> torch.Tensor:
    """Noise-heavy timestep re-map (SD3/FlowWM), in OUR convention tau=0 = noise.

    The SD3 formula a*t/(1+(a-1)t) concentrates mass toward t=1 under the
    t=1=NOISE convention; our interpolation x_tau=(1-tau)x0+tau*x1 puts noise at
    tau=0, so the correct map is its inverse, concentrating toward tau=0. The
    first version had the direction flipped -- training never saw tau near 0, so
    Euler sampling STARTED in an untrained regime and every sample decoded to
    noise regardless of conditioning (the observed joint==ego==none collapse).
    """
    return u / (alpha - (alpha - 1.0) * u)


class _TimeEmb(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden // 2, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden))
        half = hidden // 4
        self.register_buffer("freq", 2 * math.pi * torch.logspace(0, 3, half))

    def forward(self, tau):                                   # (N,) in [0,1]
        ang = tau[:, None] * self.freq[None]
        return self.net(torch.cat([ang.sin(), ang.cos()], -1))


class FMWorldModel(nn.Module):
    """Velocity field u_theta over pooled future-feature tokens.

    Token space: the future crop (C=256, 32, 64) is avg-pooled by ``pool`` to a
    (32/pool x 64/pool) grid of C-dim tokens and standardised per channel with
    fixed stats -- flow matching runs there; decoders consume the SAME space, so
    the one-step projection is directly decodable.
    """

    def __init__(self, in_channels=256, hidden=256, n_layers=6, n_heads=8,
                 horizons=(2, 4, 8), num_classes=3, traj_len=8, hist_len=2,
                 relation_dim=10, pool=4, cond_mode="ego", alpha_shift=15.0):
        super().__init__()
        self.horizons = tuple(horizons)
        self.hidden = hidden
        self.pool = pool
        self.grid_hw = (32 // pool, 64 // pool)
        self.n_tok = self.grid_hw[0] * self.grid_hw[1]
        self.cond_mode = cond_mode
        self.alpha_shift = alpha_shift
        self.in_channels = in_channels

        # context: current crop through a (trainable) encoder + trajectory memory
        self.encoder = LocalEncoder(in_channels, hidden, stride=8)
        self.memory = SpaceTimeMemory(hidden, traj_len, relation_dim, num_classes)
        self.traj_enc = TrajEncoder(traj_len, hidden)
        self.hist_enc = TrajEncoder(hist_len, hidden)
        self.class_emb = nn.Embedding(num_classes, hidden)
        self.role_emb = nn.Embedding(2, hidden)
        self.horizon_emb = nn.Embedding(len(self.horizons), hidden)
        self.pe_proj = nn.Linear(hidden, hidden)
        self.time_emb = _TimeEmb(hidden)
        self.dropped_emb = nn.Parameter(torch.zeros(1, 1, 1, hidden))   # [DROPPED] plan token
        nn.init.normal_(self.dropped_emb, std=0.02)

        self.x_in = nn.Linear(in_channels, hidden)
        self.blocks = nn.ModuleList([_Block(hidden, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.v_head = nn.Linear(hidden, in_channels)
        nn.init.normal_(self.v_head.weight, std=1e-2)
        nn.init.zeros_(self.v_head.bias)

        # target-space standardisation (running stats, frozen after warmup)
        self.register_buffer("t_mean", torch.zeros(in_channels))
        self.register_buffer("t_std", torch.ones(in_channels))
        self.register_buffer("t_count", torch.zeros(1))

    # ---------------- target space ----------------
    def to_tokens(self, feat, stats=None):
        """(N, C, 32, 64) crop -> standardised tokens (N, K, C).

        ``stats``: optional (mean, std) SNAPSHOT -- the running buffers mutate
        in place, so anything that participates in autograd must use a clone.
        """
        mean, std = stats if stats is not None else (self.t_mean, self.t_std)
        z = F.avg_pool2d(feat.float(), self.pool)                     # (N,C,h,w)
        z = z.flatten(2).transpose(1, 2)                              # (N,K,C)
        return (z - mean) / std

    @torch.no_grad()
    def update_stats(self, feat, cap: float = 2000.0):
        if float(self.t_count) >= cap:
            return
        z = F.avg_pool2d(feat.float(), self.pool).flatten(2).transpose(1, 2)
        m, s = z.mean((0, 1)), z.std((0, 1)).clamp_min(1e-3)
        n = float(self.t_count)
        w = 1.0 / (n + 1.0)
        self.t_mean.mul_(1 - w).add_(w * m)
        self.t_std.mul_(1 - w).add_(w * s)
        self.t_count += 1

    # ---------------- conditioning ----------------
    def build_context(self, b, horizon_idx):
        """Shared context tensors from a stage-5 batch (B, A, ...)."""
        bsz, a = b["class_ids"].shape
        ba = bsz * a
        dev = b["U_t"].device
        tokens, enc_hw = self.encoder(b["U_t"].float().flatten(0, 1))
        pe_q = self.pe_proj(metric_pe(
            _token_centres(enc_hw, (-15.75, 15.75, -7.75, 7.75), dev), self.hidden))
        ctx = tokens + pe_q[None]

        nt, nm = b["neighbor_traj"], b["neighbor_traj_mask"]
        eye = torch.eye(a, device=dev, dtype=torch.bool)[None]
        if self.cond_mode == "ego":
            # keep each focal's own plan and the EGO's plan; other rows -> [DROPPED]
            keep = eye.clone()
            keep[:, :, 0] = True                                       # ego is actor 0
        elif self.cond_mode == "none":
            keep = torch.zeros_like(eye)
        else:
            keep = torch.ones_like(eye)
        keep = keep.expand(bsz, a, a)
        nt = nt * keep[..., None, None]
        nm = nm * keep[..., None]
        mem, _ = self.memory(nt, nm, b["neighbor_pos"], b["relation_feats"],
                             b["class_ids"], b["role_ids"])
        n_slot = mem.shape[2] // a
        drop = (~keep)[..., None, None].float() * self.dropped_emb     # (B,A,A,1,H)
        drop = drop.expand(bsz, a, a, n_slot, self.hidden).reshape(mem.shape)
        mem = (mem + drop).reshape(ba, -1, self.hidden)

        cond = self.class_emb(b["class_ids"]) + self.role_emb(b["role_ids"])
        cond = cond + self.hist_enc(b["hist_traj"], b["hist_mask"])
        if self.cond_mode != "none":
            st = b["self_traj"] * 1.0
            cond = cond + self.traj_enc(st, b["self_traj_mask"])
        cond = cond.reshape(ba, self.hidden)
        cond = cond + self.horizon_emb.weight[horizon_idx][None]

        kpm = None
        if "actor_mask" in b:
            kpm = (~b["actor_mask"][:, None, :].expand(bsz, a, a).bool())
            kpm = kpm.repeat_interleave(mem.shape[1] // a, dim=2).reshape(ba, -1).clone()
            kpm[kpm.all(dim=1), 0] = False
        return ctx, mem, cond, kpm

    def velocity(self, x_tau, tau, ctx, mem, cond, kpm):
        """u_theta: (N, K, C), tau (N,)."""
        h = self.x_in(x_tau) + self.pe_proj(metric_pe(
            _grid_centres(self.grid_hw, (-15.75, 15.75, -7.75, 7.75), x_tau.device),
            self.hidden))[None]
        c = cond + self.time_emb(tau)
        # query stream = noisy target tokens; memory = [context tokens ; plan memory]
        full_mem = torch.cat([ctx, mem], dim=1)
        full_kpm = None
        if kpm is not None:
            full_kpm = torch.cat([torch.zeros(kpm.shape[0], ctx.shape[1],
                                              dtype=torch.bool, device=kpm.device), kpm], 1)
        for blk in self.blocks:
            h = blk(h, full_mem, c, key_padding_mask=full_kpm)
        return self.v_head(self.out_norm(h))

    # ---------------- training loss ----------------
    def fm_loss(self, b, occ_dec=None, gamma: float = 2.0, w_task: float = 0.5):
        """FM MSE + timestep-weighted task loss through the one-step projection."""
        dev = b["U_t"].device
        bsz, a = b["class_ids"].shape
        logs, total = {}, 0.0
        for h in self.horizons:                       # stats first: they mutate in place
            self.update_stats(b[f"fut_feat_{h}"].float().flatten(0, 1))
        stats = (self.t_mean.clone(), self.t_std.clone())
        self._stats_snapshot = stats                  # unstandardise uses the same snapshot
        for hi, h in enumerate(self.horizons):
            x1_feat = b[f"fut_feat_{h}"].float().flatten(0, 1)
            x1 = self.to_tokens(x1_feat, stats)                         # (BA,K,C)
            vld = (b[f"fut_feat_valid_{h}"].flatten(0, 1)
                   * b["actor_mask"].flatten(0, 1).float()).to(dev)
            ctx, mem, cond, kpm = self.build_context(b, hi)
            x0 = torch.randn_like(x1)
            tau = fm_timestep_shift(torch.rand(x1.shape[0], device=dev), self.alpha_shift)
            x_tau = (1 - tau)[:, None, None] * x0 + tau[:, None, None] * x1
            u_star = x1 - x0
            u = self.velocity(x_tau, tau, ctx, mem, cond, kpm)
            l_fm = (((u - u_star) ** 2).mean((1, 2)) * vld).sum() / vld.sum().clamp_min(1)
            total = total + l_fm
            logs[f"fm/{h}"] = float(l_fm.detach())

            if occ_dec is not None:
                x1_hat = x_tau + (1 - tau)[:, None, None] * u           # one-step projection
                logit = occ_dec(self.unstandardise(x1_hat), self.grid_hw)[:, 0]
                occ_t = b[f"occ_tgt_{h}"].float().flatten(0, 1)
                occ_t = F.adaptive_max_pool2d(occ_t[:, None], logit.shape[-2:])[:, 0]
                w = (tau ** gamma) * vld                                # noisy tau -> low weight
                l_task = (F.binary_cross_entropy_with_logits(
                    logit, occ_t, reduction="none").mean((1, 2)) * w).sum() / w.sum().clamp_min(1)
                total = total + w_task * l_task
                logs[f"task/{h}"] = float(l_task.detach())
        return total, logs

    def unstandardise(self, x_tok):
        """Tokens back to feature scale, reshaped (N, C, h, w) for the decoders."""
        mean, std = getattr(self, "_stats_snapshot", (self.t_mean, self.t_std))
        z = x_tok * std + mean
        n, k, c = z.shape
        return z.transpose(1, 2).reshape(n, c, *self.grid_hw)


def _token_centres(grid_hw, rng, dev):
    h, w = grid_hw
    x0, x1_, y0, y1 = rng
    xs = torch.linspace(x0, x1_, w + 1, device=dev)[:-1] + (x1_ - x0) / (2 * w)
    ys = torch.linspace(y0, y1, h + 1, device=dev)[:-1] + (y1 - y0) / (2 * h)
    gy, gx = _meshgrid_ij(ys, xs)
    return torch.stack([gx, gy], -1).reshape(-1, 2)


_grid_centres = _token_centres


@torch.no_grad()
def euler_sample(model: FMWorldModel, b, horizon_idx: int, n_samples: int = 8,
                 n_steps: int = 25, generator: Optional[torch.Generator] = None):
    """N future-feature samples per actor: (S, BA, K, C) standardised tokens."""
    dev = b["U_t"].device
    bsz, a = b["class_ids"].shape
    ctx, mem, cond, kpm = model.build_context(b, horizon_idx)
    outs = []
    for _ in range(n_samples):
        x = torch.randn(bsz * a, model.n_tok, model.in_channels,
                        device=dev, generator=generator)
        for k in range(n_steps):
            t0 = k / n_steps
            tau = torch.full((x.shape[0],), t0, device=dev)
            u = model.velocity(x, tau, ctx, mem, cond, kpm)
            x = x + u / n_steps
        outs.append(x)
    return torch.stack(outs)
