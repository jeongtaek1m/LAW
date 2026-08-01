"""Multi-channel BEV rasterizer for the GT-raster oracle world model.

Rasterizes dynamic agent boxes (grouped into vehicle / pedestrian / cyclist,
design Section 4.2) and optional static map context (drivable area, dividers,
ped-crossings) into a dense BEV tensor expressed in a *given target frame*.

The target frame is whatever frame the caller supplies boxes/map in:
  * global ego-centric BEV  B_t^ego     -> boxes/map in ego(t) frame
  * future scene BEV        B*_{t+h}     -> boxes/map in ego(t+h) frame

The convention matches :mod:`.geometry`: x = longitudinal (forward), y = lateral
(left); BEV tensor ``[Cc, H, W]`` with W spanning x over ``bev_range`` and H
spanning y. Agent-centric local latents are obtained by
:func:`geometry.crop_warp_local_bev` on the output of this rasterizer.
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

# dynamic class groups
VEHICLE, PEDESTRIAN, CYCLIST = 0, 1, 2
N_DYN = 3
# channel layout: [occupancy, vehicle, pedestrian, cyclist, drivable, divider, ped_crossing]
CH_OCC, CH_VEH, CH_PED, CH_CYC, CH_DRIVABLE, CH_DIVIDER, CH_PEDX = range(7)
N_CHANNELS = 7


def category_to_group(category_name: str) -> int:
    """Map a nuScenes category_name to a dynamic group id, or -1 (static/ignore)."""
    if category_name.startswith("vehicle.bicycle") or category_name.startswith("vehicle.motorcycle"):
        return CYCLIST
    if category_name.startswith("vehicle"):
        return VEHICLE
    if category_name.startswith("human"):
        return PEDESTRIAN
    return -1


def _metric_to_pix(x, y, bev_range, hw):
    x_min, x_max, y_min, y_max = bev_range
    H, W = hw
    col = (x - x_min) / (x_max - x_min) * (W - 1)
    row = (y - y_min) / (y_max - y_min) * (H - 1)
    return col, row


def _box_corners(cx, cy, yaw, l, w):
    """4 corners (metric) of a box centred at (cx,cy), heading yaw, length l (along x), width w (along y)."""
    dx, dy = l / 2.0, w / 2.0
    corners = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]])  # local
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return corners @ R.T + np.array([cx, cy])


def rasterize_bev(boxes: np.ndarray,
                  groups: np.ndarray,
                  bev_range: Sequence[float],
                  hw,
                  map_polys: dict = None) -> torch.Tensor:
    """Rasterize a BEV in the target frame.

    Args:
        boxes: (N, 5) rows (x, y, yaw, l, w) in the target metric frame.
        groups: (N,) dynamic group id per box (VEHICLE/PEDESTRIAN/CYCLIST) or -1.
        bev_range: (x_min, x_max, y_min, y_max).
        hw: (H, W) output grid size.
        map_polys: optional dict with keys 'drivable','divider','ped_crossing',
            each a list of (M,2) metric polylines/polygons in the target frame.
    Returns:
        (N_CHANNELS, H, W) float32 tensor.
    """
    assert _HAS_CV2, "opencv (cv2) required for rasterization"
    H, W = hw
    canvas = np.zeros((N_CHANNELS, H, W), dtype=np.float32)

    # static map first (background)
    if map_polys is not None:
        for key, ch, closed in [("drivable", CH_DRIVABLE, True),
                                 ("divider", CH_DIVIDER, False),
                                 ("ped_crossing", CH_PEDX, True)]:
            for poly in map_polys.get(key, []):
                if len(poly) < 2:
                    continue
                col, row = _metric_to_pix(poly[:, 0], poly[:, 1], bev_range, hw)
                pts = np.stack([col, row], axis=-1).round().astype(np.int32)
                if closed and len(pts) >= 3:
                    cv2.fillPoly(canvas[ch], [pts], 1.0)
                else:
                    cv2.polylines(canvas[ch], [pts], False, 1.0, thickness=2)

    # dynamic boxes
    for i in range(len(boxes)):
        cx, cy, yaw, l, w = boxes[i]
        g = int(groups[i])
        corners = _box_corners(cx, cy, yaw, l, w)
        col, row = _metric_to_pix(corners[:, 0], corners[:, 1], bev_range, hw)
        pts = np.stack([col, row], axis=-1).round().astype(np.int32)
        cv2.fillConvexPoly(canvas[CH_OCC], pts, 1.0)
        if g == VEHICLE:
            cv2.fillConvexPoly(canvas[CH_VEH], pts, 1.0)
        elif g == PEDESTRIAN:
            cv2.fillConvexPoly(canvas[CH_PED], pts, 1.0)
        elif g == CYCLIST:
            cv2.fillConvexPoly(canvas[CH_CYC], pts, 1.0)

    return torch.from_numpy(canvas)
