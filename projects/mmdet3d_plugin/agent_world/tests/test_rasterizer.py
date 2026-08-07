"""Rasterizer + crop-warp coordinate sanity (design Priority 1: verify the focal
actor sits at the local origin after canonicalization).

    python projects/mmdet3d_plugin/agent_world/tests/test_rasterizer.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import os
import sys

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from agent_world.rasterizer import (  # noqa: E402
    rasterize_bev, VEHICLE, CH_VEH, CH_DIVIDER,
)
from agent_world.geometry import (  # noqa: E402
    crop_warp_local_bev, metric_to_bev_pix,
)

BEV_RANGE = (-50.0, 50.0, -50.0, 50.0)
BEV_HW = (200, 200)
LOCAL_RANGE = (-30.0, 30.0, -10.0, 10.0)
LOCAL_HW = (40, 120)


def test_focal_box_centered_after_crop():
    # a vehicle at (20, 5) heading 0.7 rad, plus a divider line
    boxes = np.array([[20.0, 5.0, 0.7, 4.5, 2.0]])
    groups = np.array([VEHICLE])
    divider = [np.array([[10.0, -5.0], [30.0, -5.0]])]
    bev = rasterize_bev(boxes, groups, BEV_RANGE, BEV_HW,
                        map_polys={"divider": divider})
    assert bev.shape == (7, 200, 200)
    assert bev[CH_VEH].sum() > 0, "vehicle not rasterized"
    assert bev[CH_DIVIDER].sum() > 0, "divider not rasterized"

    # crop into the vehicle's own canonical frame
    actor = torch.tensor([[20.0, 5.0, 0.7]])
    crop = crop_warp_local_bev(bev.unsqueeze(0), actor, BEV_RANGE, LOCAL_RANGE, LOCAL_HW)
    veh = crop[0, CH_VEH]
    assert veh.sum() > 0, "vehicle missing from local crop"

    # centroid of the vehicle blob should be at the local origin (grid centre)
    ys, xs = torch.where(veh > 0.3)
    cr, cc = ys.float().mean().item(), xs.float().mean().item()
    exp = metric_to_bev_pix(torch.tensor([[0.0, 0.0]]), LOCAL_RANGE, LOCAL_HW)[0]
    err = ((cr - exp[1].item()) ** 2 + (cc - exp[0].item()) ** 2) ** 0.5
    assert err < 3.0, f"focal centroid at ({cr:.1f},{cc:.1f}), expected ~({exp[1]:.1f},{exp[0]:.1f}), err {err:.2f}px"
    print(f"  [ok] focal box centred after crop (centroid err {err:.2f}px)")


def test_heading_canonical_in_crop():
    # box heading +x in its own frame -> its long axis should span the crop's x (width)
    boxes = np.array([[0.0, 0.0, np.pi / 2, 6.0, 2.0]])  # heading +y in ego frame
    bev = rasterize_bev(boxes, np.array([VEHICLE]), BEV_RANGE, BEV_HW)
    actor = torch.tensor([[0.0, 0.0, np.pi / 2]])
    crop = crop_warp_local_bev(bev.unsqueeze(0), actor, BEV_RANGE, LOCAL_RANGE, LOCAL_HW)
    veh = crop[0, CH_VEH] > 0.3
    ys, xs = torch.where(veh)
    x_span = xs.max().item() - xs.min().item()
    y_span = ys.max().item() - ys.min().item()
    # after canonicalization the length (6 m) lies along local +x (width) -> x_span > y_span
    assert x_span > y_span, f"heading not canonicalized: x_span {x_span} !> y_span {y_span}"
    print(f"  [ok] heading canonicalized in crop (x_span {x_span} > y_span {y_span})")


def main():
    print("Running rasterizer + crop coordinate tests...")
    test_focal_box_centered_after_crop()
    test_heading_canonical_in_crop()
    print("\nRasterizer coordinate tests PASSED.")


if __name__ == "__main__":
    main()
