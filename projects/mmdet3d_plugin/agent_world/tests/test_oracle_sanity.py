"""Coordinate sanity on real oracle scenes (design Priority 1 / Risk 5):

  * every focal actor sits at the local origin of its CURRENT crop U_{i,t}
  * every *valid* focal actor sits at the local origin of its FUTURE crop
    U*_{i,t+h}  -> confirms current & future crops track the SAME actor and the
    future target is built in the future pose/frame (design 10.2)
  * self-trajectory magnitude matches the actor's real global displacement
    (frame-invariant cross-check that trajectories come from real annotations)

Also saves a visualization montage. Requires a built cache:
    python projects/mmdet3d_plugin/agent_world/oracle_builder.py --num-samples 40 \
        --out data/agent_world_oracle/cache_test.pkl
    python projects/mmdet3d_plugin/agent_world/tests/test_oracle_sanity.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import os
import pickle
import sys

import numpy as np
import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from agent_world.oracle_dataset import (  # noqa: E402
    build_scene_tensors, BevCfg, _to_frame_boxes,
)
from agent_world.rasterizer import CH_OCC, rasterize_bev  # noqa: E402
from agent_world.geometry import (  # noqa: E402
    metric_to_bev_pix, crop_warp_local_bev,
)

CACHE = "data/agent_world_oracle/cache_test.pkl"


def _focal_only_centroid_err(scene, frame_idx, inst, pose_xyyaw, cfg):
    """Rasterize ONLY the focal box, crop at its pose, measure centroid vs local origin.

    Isolates the focal from other agents -> directly checks the dataset's pose
    handling on real data through the validated raster+crop path.
    """
    fr = scene["frames"][frame_idx]
    if inst not in fr["inst"]:
        return None
    j = fr["inst"].index(inst)
    bx = _to_frame_boxes(fr["boxes"][j:j + 1], fr["ego_t"], fr["ego_yaw"])
    bev = rasterize_bev(bx, fr["groups"][j:j + 1], cfg.bev_range, cfg.bev_hw)
    crop = crop_warp_local_bev(bev.unsqueeze(0), torch.tensor(pose_xyyaw, dtype=torch.float32)[None],
                               cfg.bev_range, cfg.local_range, cfg.local_hw)
    ys, xs = torch.where(crop[0, CH_OCC] > 0.3)
    if len(ys) == 0:
        return None
    cr, cc = ys.float().mean().item(), xs.float().mean().item()
    exp = metric_to_bev_pix(torch.tensor([[0.0, 0.0]]), cfg.local_range, cfg.local_hw)[0]
    return ((cr - exp[1].item()) ** 2 + (cc - exp[0].item()) ** 2) ** 0.5


def _center_occupancy(crop_occ, local_hw):
    """Mean occupancy in a central ~vehicle-sized window (focal should occupy origin)."""
    H, W = local_hw
    r0, c0 = H // 2, W // 2
    win = crop_occ[max(0, r0 - 2):r0 + 3, max(0, c0 - 4):c0 + 5]
    return win.mean().item()


def main():
    assert os.path.exists(CACHE), f"missing cache {CACHE}; run oracle_builder first"
    cache = pickle.load(open(CACHE, "rb"))
    scenes = cache["scenes"]
    cfg = BevCfg()
    print(f"loaded {len(scenes)} scenes")

    cur_errs, fut_errs, traj_mag_err = [], [], []
    cur_occ, fut_occ = [], []
    n_focal_total = n_valid_future = 0
    for scene in scenes[:20]:
        d = build_scene_tensors(scene, cfg)
        N = d["n_focal"]; n_focal_total += N
        for k, inst in enumerate(scene["focal_inst"]):
            e = _focal_only_centroid_err(scene, 0, inst, d["focal_pose_t"][k].tolist(), cfg)
            if e is not None:
                cur_errs.append(e)
            cur_occ.append(_center_occupancy(d["U_t"][k, CH_OCC], cfg.local_hw))
            for o in cfg.horizon_offsets:
                if d["valid"][o][k] > 0:
                    n_valid_future += 1
                    ef = _focal_only_centroid_err(scene, o, inst,
                                                  d["focal_pose_future"][o][k].tolist(), cfg)
                    if ef is not None:
                        fut_errs.append(ef)
                    fut_occ.append(_center_occupancy(d["U_future"][o][k, CH_OCC], cfg.local_hw))
        # trajectory magnitude cross-check vs real global displacement
        frames = scene["frames"]
        for k, inst in enumerate(scene["focal_inst"]):
            fr6 = frames[6]
            if inst in fr6["inst"] and inst in frames[0]["inst"]:
                g0 = frames[0]["boxes"][frames[0]["inst"].index(inst), :2]
                g6 = fr6["boxes"][fr6["inst"].index(inst), :2]
                real_disp = np.linalg.norm(g6 - g0)
                traj_disp = torch.norm(d["self_traj"][k, -1]).item()
                traj_mag_err.append(abs(real_disp - traj_disp))

    cur = np.array(cur_errs); fut = np.array(fut_errs); tm = np.array(traj_mag_err)
    print(f"\nfocal actors: {n_focal_total}, valid future targets: {n_valid_future}")
    print(f"focal-only CURRENT crop centroid err (px): mean {cur.mean():.2f}, p95 {np.percentile(cur,95):.2f}")
    print(f"focal-only FUTURE  crop centroid err (px): mean {fut.mean():.2f}, p95 {np.percentile(fut,95):.2f}")
    print(f"central-window occupancy: current {np.mean(cur_occ):.2f}, future {np.mean(fut_occ):.2f}")
    print(f"self_traj vs real global displacement err (m): mean {tm.mean():.3f}, max {tm.max():.3f}")

    assert cur.mean() < 3.0, "focal not centred in current crop (pose bug)"
    assert fut.mean() < 3.0, "focal not centred in future crop (future pose/frame wrong)"
    assert np.mean(cur_occ) > 0.3, "focal not occupying local origin in current crop"
    assert tm.mean() < 0.5, "self_traj disagrees with real global displacement"
    print("\n[ok] current & future crops track the same actor; trajectories match real annotations")

    # visualization montage
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = build_scene_tensors(scenes[0], cfg)
        k = 0
        fig, ax = plt.subplots(1, 1 + len(cfg.horizon_offsets), figsize=(4 * (1 + len(cfg.horizon_offsets)), 3))
        ax[0].imshow(d["U_t"][k, CH_OCC], origin="lower"); ax[0].set_title("U_t (occ)")
        for i, o in enumerate(cfg.horizon_offsets):
            ax[i + 1].imshow(d["U_future"][o][k, CH_OCC], origin="lower")
            ax[i + 1].set_title(f"U*_t+{o//2}s valid={int(d['valid'][o][k])}")
        for a in ax:
            a.axhline(cfg.local_hw[0] / 2, color="r", lw=0.5); a.axvline(cfg.local_hw[1] / 2, color="r", lw=0.5)
        out = "/tmp/claude-1016/-home-jeongtae-LAW/a1997d90-3531-4767-8f15-ad342b997b18/scratchpad/oracle_crops.png"
        plt.tight_layout(); plt.savefig(out, dpi=80); print(f"saved viz -> {out}")
    except Exception as e:
        print(f"(viz skipped: {e})")


if __name__ == "__main__":
    main()
