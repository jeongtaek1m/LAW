"""Agent-centric coordinate geometry for the Shared Agent-Centric BEV World Model.

This module implements Priority-1 "Coordinate Validation" primitives from
``shared_agent_centric_bev_world_model_design.md`` (Sections 7, 8 and the
Section 30 geometry checklist). Everything here is model-agnostic pure geometry
so it can be unit-tested against synthetic inputs before any training
(mitigating design Risk 5, "Coordinate Alignment Error").

Coordinate convention (documented and enforced by the unit tests)
-----------------------------------------------------------------
* Metric ego frame: ``x`` = longitudinal (forward +), ``y`` = lateral (left +),
  heading ``psi`` = yaw about +z, CCW positive, ``psi = 0`` points along +x.
  A point ahead of an actor is at local ``(+x, 0)``.
* SE(2) actor pose ``(x_i, y_i, psi_i)`` maps a point from the actor-local frame
  into the ego frame (design Eq. 7.2)::

      p_ego = R(psi_i) @ p_local + t_i          # agent -> ego
      p_local = R(-psi_i) @ (p_ego - t_i)       # ego   -> agent

* BEV tensor layout: ``[B, C, H, W]``. Width ``W`` spans metric ``x`` from
  ``x_min`` (col 0) to ``x_max`` (col W-1); height ``H`` spans metric ``y`` from
  ``y_min`` (row 0) to ``y_max`` (row H-1). ``grid_sample`` normalized coords are
  ``x_norm in [-1, 1]`` across W and ``y_norm in [-1, 1]`` across H.

All functions accept/return torch tensors and are batched on the leading dim
unless noted. ``float64`` is used internally for matrix composition to keep the
round-trip error negligible; callers pass whatever dtype they like.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "rot2d",
    "se2_matrix",
    "invert_se2",
    "ego_to_agent_matrix",
    "transform_points",
    "transform_trajectory",
    "metric_to_norm_matrix",
    "local_grid_to_metric_matrix",
    "build_local_affine_theta",
    "crop_warp_local_bev",
    "metric_to_bev_pix",
    "bev_pix_to_metric",
    "pairwise_relation_features",
]


# ---------------------------------------------------------------------------
# SE(2) transforms (Section 7.2, 8)
# ---------------------------------------------------------------------------
def rot2d(psi: torch.Tensor) -> torch.Tensor:
    """Batched 2x2 rotation matrices R(psi). ``psi``: (...,) -> (..., 2, 2)."""
    c, s = torch.cos(psi), torch.sin(psi)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def se2_matrix(x: torch.Tensor, y: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """Homogeneous 3x3 SE(2) matrix mapping *local -> ego* for pose (x, y, psi).

    Inputs are broadcastable (...,) tensors; output is (..., 3, 3).
    """
    x, y, psi = torch.broadcast_tensors(x, y, psi)
    c, s = torch.cos(psi), torch.sin(psi)
    o, l = torch.zeros_like(x), torch.ones_like(x)
    row0 = torch.stack([c, -s, x], dim=-1)
    row1 = torch.stack([s, c, y], dim=-1)
    row2 = torch.stack([o, o, l], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def invert_se2(T: torch.Tensor) -> torch.Tensor:
    """Analytic inverse of a (..., 3, 3) SE(2) matrix (faster/stabler than inverse())."""
    R = T[..., :2, :2]
    t = T[..., :2, 2:3]
    Rt = R.transpose(-1, -2)
    tinv = -Rt @ t
    out = torch.zeros_like(T)
    out[..., :2, :2] = Rt
    out[..., :2, 2:3] = tinv
    out[..., 2, 2] = 1.0
    return out


def ego_to_agent_matrix(x_i: torch.Tensor, y_i: torch.Tensor, psi_i: torch.Tensor) -> torch.Tensor:
    """T_{ego->i}: maps a point expressed in the ego frame into actor i's local frame.

    This is the inverse of ``se2_matrix`` (which is local->ego). Design Eq. 7.2.
    """
    return invert_se2(se2_matrix(x_i, y_i, psi_i))


def transform_points(T: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Apply a (..., 3, 3) SE(2) matrix to points (..., N, 2). Returns (..., N, 2)."""
    ones = torch.ones_like(pts[..., :1])
    homo = torch.cat([pts, ones], dim=-1)              # (..., N, 3)
    out = homo @ T.transpose(-1, -2)                    # (..., N, 3)
    return out[..., :2]


def transform_trajectory(traj_ego: torch.Tensor, x_i, y_i, psi_i) -> torch.Tensor:
    """Transform trajectory point(s) given in the ego frame into actor i's frame.

    ``traj_ego``: (..., T, 2) absolute positions in the ego metric frame.
    Returns the same shape expressed in actor i's canonical local frame
    (design Section 8, ``tau_j^{(i)} = T_{ego->i} tau_j^{ego}``).
    """
    T = ego_to_agent_matrix(torch.as_tensor(x_i), torch.as_tensor(y_i), torch.as_tensor(psi_i))
    T = T.to(traj_ego.dtype).to(traj_ego.device)
    return transform_points(T, traj_ego)


# ---------------------------------------------------------------------------
# Metric <-> BEV pixel helpers (Section 30 "metric-to-BEV coordinate conversion")
# ---------------------------------------------------------------------------
def metric_to_bev_pix(pts_xy: torch.Tensor, bev_range: Sequence[float], hw: Tuple[int, int]) -> torch.Tensor:
    """Metric (x, y) -> continuous pixel (col, row) under the module convention.

    ``bev_range`` = (x_min, x_max, y_min, y_max); ``hw`` = (H, W).
    col spans x over W, row spans y over H. Returns (..., 2) as (col, row).
    """
    x_min, x_max, y_min, y_max = bev_range
    H, W = hw
    x, y = pts_xy[..., 0], pts_xy[..., 1]
    col = (x - x_min) / (x_max - x_min) * (W - 1)
    row = (y - y_min) / (y_max - y_min) * (H - 1)
    return torch.stack([col, row], dim=-1)


def bev_pix_to_metric(pix_cr: torch.Tensor, bev_range: Sequence[float], hw: Tuple[int, int]) -> torch.Tensor:
    """Inverse of :func:`metric_to_bev_pix`. ``pix_cr`` = (col, row) -> metric (x, y)."""
    x_min, x_max, y_min, y_max = bev_range
    H, W = hw
    col, row = pix_cr[..., 0], pix_cr[..., 1]
    x = col / (W - 1) * (x_max - x_min) + x_min
    y = row / (H - 1) * (y_max - y_min) + y_min
    return torch.stack([x, y], dim=-1)


# ---------------------------------------------------------------------------
# Agent-centric CropWarp (Section 7.3): U_{i,t} = CropWarp(B_t^ego, T_{ego->i})
# ---------------------------------------------------------------------------
def metric_to_norm_matrix(bev_range: Sequence[float], dtype=torch.float64) -> torch.Tensor:
    """3x3 affine mapping ego metric (x, y) -> grid_sample normalized (x_n, y_n) in [-1, 1]."""
    x_min, x_max, y_min, y_max = bev_range
    sx = 2.0 / (x_max - x_min)
    sy = 2.0 / (y_max - y_min)
    bx = -(x_max + x_min) / (x_max - x_min)
    by = -(y_max + y_min) / (y_max - y_min)
    return torch.tensor([[sx, 0.0, bx], [0.0, sy, by], [0.0, 0.0, 1.0]], dtype=dtype)


def local_grid_to_metric_matrix(local_range: Sequence[float], dtype=torch.float64) -> torch.Tensor:
    """3x3 affine mapping local grid_sample normalized coords -> local metric (x, y).

    ``local_range`` = (lx_min, lx_max, ly_min, ly_max). The actor sits at metric
    (0, 0); with a symmetric range that is the grid center.
    """
    lx_min, lx_max, ly_min, ly_max = local_range
    ax = (lx_max - lx_min) / 2.0
    ay = (ly_max - ly_min) / 2.0
    cx = (lx_max + lx_min) / 2.0
    cy = (ly_max + ly_min) / 2.0
    return torch.tensor([[ax, 0.0, cx], [0.0, ay, cy], [0.0, 0.0, 1.0]], dtype=dtype)


def build_local_affine_theta(actor_xytheta: torch.Tensor,
                             bev_range: Sequence[float],
                             local_range: Sequence[float]) -> torch.Tensor:
    """Build per-actor ``theta`` (N, 2, 3) for ``F.affine_grid``.

    Maps LOCAL output normalized coords -> EGO-BEV input normalized coords, i.e.
    the composition (local norm)->(local metric)->(ego metric)->(ego norm):

        theta = M_metric2norm @ M_agent2ego @ M_localnorm2metric

    ``actor_xytheta``: (N, 3) with columns (x_i, y_i, psi_i) in the ego metric frame.
    """
    actor = actor_xytheta.to(torch.float64)
    N = actor.shape[0]
    x_i, y_i, psi_i = actor[:, 0], actor[:, 1], actor[:, 2]

    dev = actor.device                     # the constant matrices are built on CPU
    M_local = local_grid_to_metric_matrix(local_range).to(dev).unsqueeze(0).expand(N, 3, 3)
    M_a2e = se2_matrix(x_i, y_i, psi_i)                       # local metric -> ego metric
    M_norm = metric_to_norm_matrix(bev_range).to(dev).unsqueeze(0).expand(N, 3, 3)

    full = M_norm @ M_a2e @ M_local                          # (N, 3, 3)
    return full[:, :2, :].contiguous()


def crop_warp_local_bev(bev: torch.Tensor,
                        actor_xytheta: torch.Tensor,
                        bev_range: Sequence[float],
                        local_range: Sequence[float],
                        out_hw: Tuple[int, int],
                        mode: str = "bilinear",
                        padding_mode: str = "zeros",
                        align_corners: bool = True) -> torch.Tensor:
    """Extract canonical agent-centric local BEV crops (design Eq. 7.3).

    Args:
        bev: (C, H, W) or (1, C, H, W) global ego-centric BEV ``B_t^ego``.
        actor_xytheta: (N, 3) actor poses (x, y, psi) in the ego metric frame.
        bev_range: (x_min, x_max, y_min, y_max) metric extent of ``bev``.
        local_range: (lx_min, lx_max, ly_min, ly_max) metric extent of each crop;
            the actor is at local (0, 0), its heading aligned to local +x.
        out_hw: (H_local, W_local) output grid size.
    Returns:
        (N, C, H_local, W_local) tensor of per-actor canonical local BEV latents.
    """
    if bev.dim() == 4:
        assert bev.shape[0] == 1, "pass a single global BEV; actors are batched instead"
        bev = bev[0]
    C, H, W = bev.shape
    N = actor_xytheta.shape[0]
    Hl, Wl = out_hw

    theta = build_local_affine_theta(actor_xytheta, bev_range, local_range)
    theta = theta.to(bev.dtype).to(bev.device)               # (N, 2, 3)

    grid = F.affine_grid(theta, size=(N, C, Hl, Wl), align_corners=align_corners)
    src = bev.unsqueeze(0).expand(N, C, H, W)
    out = F.grid_sample(src, grid, mode=mode, padding_mode=padding_mode,
                        align_corners=align_corners)
    return out


# ---------------------------------------------------------------------------
# Pairwise relation features r_ij (Section 8)
# ---------------------------------------------------------------------------
def pairwise_relation_features(states: torch.Tensor,
                               classes: torch.Tensor = None,
                               ttc_eps: float = 1e-2,
                               ttc_clip: float = 30.0) -> torch.Tensor:
    """Compute pairwise relation features r_ij for a set of actors (design Section 8).

    Each r_ij is expressed in actor i's canonical local frame:
        [dx_ij, dy_ij, cos dpsi, sin dpsi, dvx, dvy, dist, inv_ttc, class_i, class_j]

    Args:
        states: (N, 5) columns (x, y, psi, vx, vy) in the shared ego metric frame.
        classes: (N,) integer class ids (optional; appended if given).
    Returns:
        (N, N, D) relation tensor; entry [i, j] is actor j relative to actor i.
    """
    N = states.shape[0]
    dtype = states.dtype
    x, y, psi = states[:, 0], states[:, 1], states[:, 2]
    vx, vy = states[:, 3], states[:, 4]

    # position of j in i's local frame
    dx_world = x[None, :] - x[:, None]                       # (N, N) = x_j - x_i
    dy_world = y[None, :] - y[:, None]
    ci, si = torch.cos(psi)[:, None], torch.sin(psi)[:, None]
    dx = ci * dx_world + si * dy_world                        # R(-psi_i) applied
    dy = -si * dx_world + ci * dy_world

    dpsi = psi[None, :] - psi[:, None]
    cos_dpsi, sin_dpsi = torch.cos(dpsi), torch.sin(dpsi)

    # relative velocity in i's local frame
    dvx_world = vx[None, :] - vx[:, None]
    dvy_world = vy[None, :] - vy[:, None]
    dvx = ci * dvx_world + si * dvy_world
    dvy = -si * dvx_world + ci * dvy_world

    dist = torch.sqrt(dx * dx + dy * dy + 1e-9)

    # closing-speed based inverse-TTC: range-rate = d/dt |p_j - p_i|
    closing = -(dx * dvx + dy * dvy) / dist                  # >0 => approaching
    inv_ttc = torch.clamp(closing / dist.clamp_min(ttc_eps), min=0.0, max=ttc_clip)

    feats = [dx, dy, cos_dpsi, sin_dpsi, dvx, dvy, dist, inv_ttc]
    r = torch.stack(feats, dim=-1).to(dtype)                 # (N, N, 8)

    if classes is not None:
        ci_ = classes[:, None].expand(N, N).to(dtype)
        cj_ = classes[None, :].expand(N, N).to(dtype)
        r = torch.cat([r, ci_[..., None], cj_[..., None]], dim=-1)
    return r
