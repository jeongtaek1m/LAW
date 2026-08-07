"""Interaction-relevance scoring for explicit world-model actor selection (design Sec. 5).

Design Eq. (Sec. 5)::

    s_i = lam_d / (d_i + eps)
        + lam_t / (TTC_i + eps)
        + lam_r * 1[route conflict]
        + lam_l * 1[same or intersecting lane]

The nuScenes oracle has no navigation route and no cheap per-agent lane
assignment, so the last two indicator terms are replaced by *documented
geometric proxies* computed from the ego frame at time ``t``:

* ``corridor``  -- proxy for "same lane": the actor is inside a longitudinal
  corridor ahead of/behind ego (|y| < ``corridor_half_width``) and roughly
  aligned or anti-aligned in heading.
* ``crossing``  -- proxy for "intersecting lane / route conflict": the actor's
  heading is transverse to ego's and its constant-velocity path crosses ego's
  longitudinal axis within the planning horizon.

IMPORTANT (design Risk 6, future leakage): every quantity here is computed from
the CURRENT frame plus PAST-derived velocity only. Selecting actors with
future-derived features would leak the answer into the input, so the caller must
pass velocities estimated from history.
"""

from __future__ import annotations

import numpy as np

__all__ = ["relevance_score", "RelevanceCfg"]


class RelevanceCfg:
    lam_d: float = 1.0
    lam_t: float = 1.0
    lam_corridor: float = 0.25
    lam_crossing: float = 0.35
    eps: float = 1.0                 # metres / seconds, keeps 1/x bounded
    ttc_max: float = 10.0            # seconds; beyond this the TTC term is ~0
    corridor_half_width: float = 4.0  # m
    corridor_align_deg: float = 35.0  # |dpsi| within this of 0 or 180 deg
    crossing_align_deg: float = 45.0  # |dpsi| at least this far from 0/180
    horizon_s: float = 4.0


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def relevance_score(pos_xy: np.ndarray,
                    yaw: np.ndarray,
                    vel_xy: np.ndarray,
                    cfg: RelevanceCfg = None) -> np.ndarray:
    """Score every actor against the ego, which is at the origin of this frame.

    Args:
        pos_xy: (M, 2) actor positions in the ego(t) metric frame.
        yaw:    (M,)   actor headings in the ego(t) frame (rad).
        vel_xy: (M, 2) actor velocities in the ego(t) frame, estimated from the
            PAST (never from future frames).
        cfg:    :class:`RelevanceCfg` overrides.
    Returns:
        (M,) relevance scores; larger = more relevant. Never uses future data.
    """
    cfg = cfg or RelevanceCfg()
    pos_xy = np.asarray(pos_xy, np.float64).reshape(-1, 2)
    yaw = np.asarray(yaw, np.float64).reshape(-1)
    vel_xy = np.asarray(vel_xy, np.float64).reshape(-1, 2)
    M = len(pos_xy)
    if M == 0:
        return np.zeros(0, np.float64)

    d = np.linalg.norm(pos_xy, axis=1)
    term_d = cfg.lam_d / (d + cfg.eps)

    # closing speed towards ego (ego is at origin with zero relative velocity in
    # this frame because pos/vel are already expressed relative to ego).
    unit = pos_xy / np.maximum(d, 1e-6)[:, None]
    closing = -(unit * vel_xy).sum(axis=1)                  # >0 => approaching
    ttc = np.where(closing > 1e-3, d / np.maximum(closing, 1e-6), np.inf)
    ttc = np.clip(ttc, 0.0, cfg.ttc_max)
    term_t = np.where(np.isfinite(ttc), cfg.lam_t / (ttc + cfg.eps), 0.0)

    # --- proxy for "same lane" ---
    dpsi = np.abs(_wrap(yaw))
    align = np.minimum(dpsi, np.pi - dpsi)                  # 0 => parallel/anti-parallel
    corridor = ((np.abs(pos_xy[:, 1]) < cfg.corridor_half_width) &
                (align < np.deg2rad(cfg.corridor_align_deg)))
    term_c = cfg.lam_corridor * corridor.astype(np.float64)

    # --- proxy for "intersecting lane / route conflict" ---
    # constant-velocity path of the actor vs ego's longitudinal axis (y = 0).
    with np.errstate(divide="ignore", invalid="ignore"):
        t_cross = np.where(np.abs(vel_xy[:, 1]) > 1e-3, -pos_xy[:, 1] / vel_xy[:, 1], np.inf)
    x_cross = pos_xy[:, 0] + vel_xy[:, 0] * np.where(np.isfinite(t_cross), t_cross, 0.0)
    crossing = ((align > np.deg2rad(cfg.crossing_align_deg)) &
                (t_cross > 0) & (t_cross < cfg.horizon_s) & (x_cross > -5.0))
    term_x = cfg.lam_crossing * crossing.astype(np.float64)

    return term_d + term_t + term_c + term_x
