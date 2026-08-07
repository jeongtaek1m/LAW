"""Synthetic unit tests for agent-centric geometry (design Section 23 Priority 1,
Risk 5 mitigation). Run standalone::

    python projects/mmdet3d_plugin/agent_world/tests/test_geometry.py

or with pytest. No dataset or GPU required.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import os
import sys

import torch

# allow "python path/to/test_geometry.py" without installing the package
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from agent_world.geometry import (  # noqa: E402
    se2_matrix,
    invert_se2,
    ego_to_agent_matrix,
    transform_points,
    transform_trajectory,
    metric_to_bev_pix,
    bev_pix_to_metric,
    build_local_affine_theta,
    crop_warp_local_bev,
    pairwise_relation_features,
)
import torch.nn.functional as F  # noqa: E402

torch.manual_seed(0)
DT = torch.float64
PI = 3.141592653589793


def _assert_close(a, b, tol, msg):
    err = (a - b).abs().max().item()
    assert err < tol, f"{msg}: max err {err:.3e} >= {tol:.1e}"
    return err


def test_se2_inverse_roundtrip():
    x = torch.randn(7, dtype=DT); y = torch.randn(7, dtype=DT); p = torch.randn(7, dtype=DT) * PI
    T = se2_matrix(x, y, p)
    I = T @ invert_se2(T)
    eye = torch.eye(3, dtype=DT).expand_as(I)
    _assert_close(I, eye, 1e-9, "se2 inverse")
    # analytic inverse == torch.inverse
    _assert_close(invert_se2(T), torch.inverse(T), 1e-9, "analytic vs torch inverse")
    print("  [ok] SE(2) inverse round-trip")


def test_ego_agent_point_roundtrip():
    pose = torch.tensor([3.0, -2.0, 0.6], dtype=DT)
    pts_ego = torch.randn(20, 2, dtype=DT) * 10
    T_e2a = ego_to_agent_matrix(pose[0], pose[1], pose[2])
    T_a2e = se2_matrix(pose[0], pose[1], pose[2])
    pts_local = transform_points(T_e2a, pts_ego)
    pts_back = transform_points(T_a2e, pts_local)
    _assert_close(pts_back, pts_ego, 1e-9, "ego->agent->ego round-trip")
    print("  [ok] ego->agent->ego point round-trip")


def test_actor_maps_to_local_origin():
    # actor's own position must land at local (0, 0)
    for _ in range(5):
        x, y, p = (torch.randn(()) * 20).to(DT), (torch.randn(()) * 20).to(DT), (torch.randn(()) * PI).to(DT)
        T = ego_to_agent_matrix(x, y, p)
        origin = transform_points(T, torch.stack([x, y])[None])  # (1,2)
        _assert_close(origin, torch.zeros(1, 2, dtype=DT), 1e-9, "actor->local origin")
    print("  [ok] actor maps to its own local origin")


def test_heading_canonicalization():
    # a point d metres AHEAD of the actor (along its heading) must map to local (+d, 0)
    d = 5.0
    for psi in [0.0, PI / 2, -PI / 2, 2.3]:
        x, y, p = 4.0, -1.0, psi
        pt_ahead = torch.tensor([[x + d * torch.cos(torch.tensor(p)),
                                  y + d * torch.sin(torch.tensor(p))]], dtype=DT)
        local = transform_trajectory(pt_ahead, x, y, p)
        _assert_close(local, torch.tensor([[d, 0.0]], dtype=DT), 1e-6,
                      f"heading canon (psi={psi})")
        # a point to the LEFT of the actor maps to local (0, +d)
        pt_left = torch.tensor([[x - d * torch.sin(torch.tensor(p)),
                                 y + d * torch.cos(torch.tensor(p))]], dtype=DT)
        local_l = transform_trajectory(pt_left, x, y, p)
        _assert_close(local_l, torch.tensor([[0.0, d]], dtype=DT), 1e-6,
                      f"left canon (psi={psi})")
    print("  [ok] heading canonicalization (forward->+x, left->+y)")


def test_metric_pixel_roundtrip():
    bev_range = (-15.0, 15.0, -30.0, 30.0)
    hw = (200, 100)  # H over y, W over x
    pts = torch.tensor([[0., 0.], [-15., -30.], [15., 30.], [7.3, -4.1]], dtype=DT)
    pix = metric_to_bev_pix(pts, bev_range, hw)
    back = bev_pix_to_metric(pix, bev_range, hw)
    _assert_close(back, pts, 1e-6, "metric<->pixel round-trip")
    # corners land on pixel extremes
    _assert_close(pix[1], torch.tensor([0.0, 0.0], dtype=DT), 1e-6, "min corner")
    _assert_close(pix[2], torch.tensor([99.0, 199.0], dtype=DT), 1e-6, "max corner")
    print("  [ok] metric<->pixel round-trip + corners")


def test_cropwarp_affine_corners_exact():
    # the crop's sampling grid corners must map exactly to R(psi)@corner_local + t
    bev_range = (-15.0, 15.0, -30.0, 30.0)
    local_range = (-30.0, 30.0, -10.0, 10.0)
    Hl, Wl = 41, 121
    actor = torch.tensor([[2.0, -3.0, 0.7], [0.0, 0.0, PI / 2]], dtype=DT)
    theta = build_local_affine_theta(actor, bev_range, local_range).to(DT)
    grid = F.affine_grid(theta, size=(2, 1, Hl, Wl), align_corners=True)  # (2,Hl,Wl,2) normalized

    # convert normalized input coords back to ego metric
    x_min, x_max, y_min, y_max = bev_range
    gx = (grid[..., 0] + 1) / 2 * (x_max - x_min) + x_min
    gy = (grid[..., 1] + 1) / 2 * (y_max - y_min) + y_min

    lx_min, lx_max, ly_min, ly_max = local_range
    corners_local = torch.tensor([
        [lx_min, ly_min],  # (row0,col0)
        [lx_max, ly_min],  # (row0,colW-1)
        [lx_min, ly_max],  # (rowH-1,col0)
        [lx_max, ly_max],  # (rowH-1,colW-1)
    ], dtype=DT)
    idx = [(0, 0), (0, Wl - 1), (Hl - 1, 0), (Hl - 1, Wl - 1)]
    for n in range(actor.shape[0]):
        x_i, y_i, psi_i = actor[n]
        c, s = torch.cos(psi_i), torch.sin(psi_i)
        R = torch.tensor([[c, -s], [s, c]], dtype=DT)
        for k, (r, cc) in enumerate(idx):
            expected = R @ corners_local[k] + torch.tensor([x_i, y_i], dtype=DT)
            got = torch.tensor([gx[n, r, cc], gy[n, r, cc]], dtype=DT)
            _assert_close(got, expected, 1e-4, f"crop corner n{n} k{k}")
    print("  [ok] CropWarp affine corners map exactly (rotation+translation)")


def test_cropwarp_blob_end_to_end():
    # place a Gaussian blob in the global BEV at a known ego position; after CropWarp
    # its peak must appear at the expected local pixel (validates grid_sample orientation).
    bev_range = (-15.0, 15.0, -30.0, 30.0)
    local_range = (-30.0, 30.0, -10.0, 10.0)
    H, W = 240, 120
    Hl, Wl = 80, 240
    bev = torch.zeros(1, H, W, dtype=torch.float32)

    actor = torch.tensor([[3.0, 5.0, PI / 2]], dtype=torch.float32)  # heading +y (left)
    # target: 8 m ahead of the actor along heading -> ego (3, 13)
    d = 8.0
    x_i, y_i, psi = 3.0, 5.0, PI / 2
    tgt_ego = torch.tensor([[x_i + d * torch.cos(torch.tensor(psi)),
                             y_i + d * torch.sin(torch.tensor(psi))]])  # (1,2)
    pix = metric_to_bev_pix(tgt_ego, bev_range, (H, W))[0]
    col, row = int(round(pix[0].item())), int(round(pix[1].item()))
    # small blob
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            rr, ccc = row + dr, col + dc
            if 0 <= rr < H and 0 <= ccc < W:
                bev[0, rr, ccc] = 1.0

    crop = crop_warp_local_bev(bev, actor, bev_range, local_range, (Hl, Wl),
                               mode="bilinear", align_corners=True)  # (1,1,Hl,Wl)
    flat = crop[0, 0]
    peak = int(torch.argmax(flat).item())
    pr, pc = divmod(peak, Wl)
    # expected local pixel for local metric (d, 0)
    exp_pix = metric_to_bev_pix(torch.tensor([[d, 0.0]]), local_range, (Hl, Wl))[0]
    ecol, erow = exp_pix[0].item(), exp_pix[1].item()
    err = ((pr - erow) ** 2 + (pc - ecol) ** 2) ** 0.5
    assert err < 3.0, f"blob landed at ({pr},{pc}) expected ~({erow:.1f},{ecol:.1f}), err {err:.2f}px"
    print(f"  [ok] CropWarp blob end-to-end (peak err {err:.2f}px)")


def test_pairwise_relations():
    # two actors: i at origin facing +x, j at (10, 0) => j is 10 m ahead of i in i's frame
    states = torch.tensor([
        [0.0, 0.0, 0.0, 1.0, 0.0],    # actor 0
        [10.0, 0.0, 0.0, 0.0, 0.0],   # actor 1 ahead
    ], dtype=DT)
    r = pairwise_relation_features(states, classes=torch.tensor([0, 1]))
    # r[0,1]: j=1 relative to i=0 -> local (dx=10, dy=0)
    _assert_close(r[0, 1, :2], torch.tensor([10.0, 0.0], dtype=DT), 1e-5, "rel pos 0->1")
    # diagonal must be zero position
    _assert_close(r[0, 0, :2], torch.zeros(2, dtype=DT), 1e-6, "self rel zero")
    # actor 0 moving +x at 1 m/s toward stationary actor 1 => approaching => inv_ttc > 0
    assert r[0, 1, 7].item() > 0, "expected positive inv-TTC when approaching"
    # rotate the frame of actor i by 90deg: j should now be on i's local +? check invariance of dist
    states2 = states.clone(); states2[0, 2] = PI / 2
    r2 = pairwise_relation_features(states2, classes=torch.tensor([0, 1]))
    _assert_close(r2[0, 1, 6], r[0, 1, 6], 1e-6, "distance frame-invariant")
    # with i facing +y, j (ahead in world +x) is to i's RIGHT -> local dy negative
    assert r2[0, 1, 1].item() < 0, "j should be on i's right after 90deg rotation"
    print("  [ok] pairwise relation features (pos, inv-TTC, frame invariance)")


def main():
    tests = [
        test_se2_inverse_roundtrip,
        test_ego_agent_point_roundtrip,
        test_actor_maps_to_local_origin,
        test_heading_canonicalization,
        test_metric_pixel_roundtrip,
        test_cropwarp_affine_corners_exact,
        test_cropwarp_blob_end_to_end,
        test_pairwise_relations,
    ]
    print(f"Running {len(tests)} geometry tests...")
    for t in tests:
        t()
    print(f"\nAll {len(tests)} geometry tests PASSED.")


if __name__ == "__main__":
    main()
