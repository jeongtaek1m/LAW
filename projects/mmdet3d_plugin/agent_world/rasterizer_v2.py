"""BEV rasterizer v2 for the GT-raster oracle.

Differences from :mod:`.rasterizer` (kept intact so the v1 experiments stay
reproducible):

* **Static obstacles are represented, but separated from the dynamic channel.**
  v1 mapped ``movable_object.*`` / ``static_object.*`` to group ``-1``, which
  dropped barriers and traffic cones from the world entirely *or* (when kept)
  merged them into the single occupancy channel. Neither is right: they are part
  of the world the actor must reason about, but they never move, so putting them
  in the *prediction target* just inflates every baseline's score with trivially
  static mass. Here they get their own input channel and are excluded from the
  dynamic occupancy target.
* **A per-box "exclude" mask** so a focal actor's own box can be removed from its
  own future-occupancy target (otherwise the target contains a blob that sits at
  the origin by construction and is trivially predictable).
* **Anti-aliased box filling** via supersampled polygon rasterization, so 1 m
  cells do not quantize a 1.7 m wide pedestrian/vehicle away.

Convention matches :mod:`.geometry`: x = longitudinal (forward +), y = lateral
(left +), tensor ``[C, H, W]`` with W spanning x and H spanning y.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False

# dynamic groups (also used as class ids by the world model)
VEHICLE, PEDESTRIAN, CYCLIST, STATIC_OBSTACLE = 0, 1, 2, 3
N_CLASSES = 3            # classes the world model conditions on (dynamic only)
N_GROUPS = 4

# channel layout
(CH_DYN, CH_VEH, CH_PED, CH_CYC, CH_STATIC, CH_DRIVABLE, CH_DIVIDER, CH_PEDX) = range(8)
N_CHANNELS = 8
CHANNEL_NAMES = ["dyn_occ", "vehicle", "pedestrian", "cyclist", "static_obs",
                 "drivable", "divider", "ped_crossing"]
DYNAMIC_CHANNELS = [CH_DYN, CH_VEH, CH_PED, CH_CYC]

_GROUP_CH = {VEHICLE: CH_VEH, PEDESTRIAN: CH_PED, CYCLIST: CH_CYC,
             STATIC_OBSTACLE: CH_STATIC}

SS = 4                   # supersampling factor for anti-aliased polygon fill


def category_to_group(category_name: str) -> int:
    """nuScenes ``category_name`` -> group id, or -1 for categories with no box semantics."""
    if category_name.startswith(("vehicle.bicycle", "vehicle.motorcycle")):
        return CYCLIST
    if category_name.startswith("vehicle"):
        return VEHICLE
    if category_name.startswith("human") or category_name.startswith("animal"):
        return PEDESTRIAN
    if category_name.startswith(("movable_object", "static_object")):
        return STATIC_OBSTACLE
    return -1


def _metric_to_pix(x, y, bev_range, hw, ss=1):
    """Metric -> (super-sampled) pixel index.

    Cell-centre convention: coarse cell ``k`` is centred on
    ``linspace(x_min, x_max, W)[k]``, which is what
    :func:`geometry.metric_to_bev_pix` and ``grid_sample(align_corners=True)``
    both assume. The ``(ss-1)/2`` offset makes the mean of a cell's ``ss`` fine
    sub-cells land exactly on that centre -- without it the super-sampled raster
    is shifted by half a coarse cell at the grid edges relative to the sampling
    grid, which silently biases every warp/crop by ~0.2 m.
    """
    x_min, x_max, y_min, y_max = bev_range
    H, W = hw
    col = (x - x_min) / (x_max - x_min) * (W - 1) * ss + (ss - 1) / 2.0
    row = (y - y_min) / (y_max - y_min) * (H - 1) * ss + (ss - 1) / 2.0
    return col, row


def box_corners(cx, cy, yaw, l, w):
    """Metric corners of a box centred at (cx, cy) with heading ``yaw``, length ``l`` (x), width ``w`` (y)."""
    dx, dy = l / 2.0, w / 2.0
    corners = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]], np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    return corners @ np.array([[c, -s], [s, c]], np.float64).T + np.array([cx, cy])


def _fill_boxes(hw, bev_range, boxes, ss=SS):
    """Anti-aliased union mask of ``boxes`` (M,5) -> float32 (H, W) in [0, 1]."""
    H, W = hw
    if len(boxes) == 0:
        return np.zeros((H, W), np.float32)
    big = np.zeros((H * ss, W * ss), np.uint8)
    for cx, cy, yaw, l, w in boxes:
        corners = box_corners(cx, cy, yaw, l, w)
        col, row = _metric_to_pix(corners[:, 0], corners[:, 1], bev_range, hw, ss)
        pts = np.stack([col, row], -1).round().astype(np.int32)
        cv2.fillConvexPoly(big, pts, 1)
    return big.reshape(H, ss, W, ss).mean(axis=(1, 3)).astype(np.float32)


def rasterize_bev(boxes: np.ndarray,
                  groups: np.ndarray,
                  bev_range: Sequence[float],
                  hw,
                  map_polys: dict = None,
                  exclude: np.ndarray = None) -> torch.Tensor:
    """Rasterize a scene already expressed in the target metric frame.

    Args:
        boxes: (M, 5) rows ``(x, y, yaw, l, w)``.
        groups: (M,) group id per box (see module constants); -1 is dropped.
        bev_range: ``(x_min, x_max, y_min, y_max)``.
        hw: ``(H, W)`` output grid.
        map_polys: optional ``{'drivable'|'divider'|'ped_crossing': [ (P,2) ... ]}``.
        exclude: optional (M,) bool mask of boxes to omit entirely (e.g. the focal
            actor's own box when building its target).
    Returns:
        ``(N_CHANNELS, H, W)`` float32 tensor.
    """
    assert _HAS_CV2, "opencv (cv2) required for rasterization"
    H, W = hw
    canvas = np.zeros((N_CHANNELS, H, W), np.float32)

    if map_polys is not None:
        for key, ch, closed in [("drivable", CH_DRIVABLE, True),
                                ("divider", CH_DIVIDER, False),
                                ("ped_crossing", CH_PEDX, True)]:
            layer = np.zeros((H, W), np.float32)
            for poly in map_polys.get(key, []):
                if len(poly) < 2:
                    continue
                col, row = _metric_to_pix(poly[:, 0], poly[:, 1], bev_range, hw)
                pts = np.stack([col, row], -1).round().astype(np.int32)
                if closed and len(pts) >= 3:
                    cv2.fillPoly(layer, [pts], 1.0)
                else:
                    cv2.polylines(layer, [pts], False, 1.0, thickness=1)
            canvas[ch] = layer

    boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
    groups = np.asarray(groups).reshape(-1)
    keep = groups >= 0
    if exclude is not None:
        keep = keep & ~np.asarray(exclude, bool).reshape(-1)
    for g, ch in _GROUP_CH.items():
        sel = keep & (groups == g)
        if sel.any():
            canvas[ch] = _fill_boxes(hw, bev_range, boxes[sel])
    canvas[CH_DYN] = np.max(canvas[[CH_VEH, CH_PED, CH_CYC]], axis=0)
    return torch.from_numpy(canvas)


def rasterize_dynamic_occ(boxes, groups, bev_range, hw, exclude=None) -> torch.Tensor:
    """Just the dynamic-occupancy channel (vehicle/pedestrian/cyclist union), (H, W)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 5)
    groups = np.asarray(groups).reshape(-1)
    keep = (groups >= 0) & (groups != STATIC_OBSTACLE)
    if exclude is not None:
        keep = keep & ~np.asarray(exclude, bool).reshape(-1)
    return torch.from_numpy(_fill_boxes(hw, bev_range, boxes[keep]))
