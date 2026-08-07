"""Priority-1 coordinate validation for the v2 oracle pipeline (design Sec. 23, 30).

Everything here runs on REAL cached nuScenes annotations -- synthetic geometry is
already covered by ``test_geometry.py``. These checks target the failure modes
that produced (and hid) wrong results before: frame mismatches, fabricated
trajectory data, future leakage, and split leakage.

Run::

    python projects/mmdet3d_plugin/agent_world/tests/test_oracle_v2.py \
        --cache data/agent_world_oracle/v2_val.pkl
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))

import argparse
import os
import pickle

import numpy as np
import torch

from agent_world.geometry import crop_warp_local_bev
from agent_world.oracle_dataset_v2 import (
    EGO_INST, SceneCfg, _boxes_to_frame, _cell_centres, _frame_scene, _se2, _se2_inv,
    actor_box_global, build_scene_tensors_v2,
)
from agent_world.rasterizer_v2 import CH_DYN, N_CLASSES, rasterize_bev
from agent_world.world_model_v3 import warp_occupancy

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'ok' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--train-cache", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()

    blob = pickle.load(open(a.cache, "rb"))
    scenes, ms = blob["scenes"], blob["map_store"]
    cfg = SceneCfg()
    ds = [build_scene_tensors_v2(s, ms, cfg) for s in scenes[:a.n]]
    print(f"Priority-1 coordinate validation on {len(ds)} real scenes\n")

    # 1 -- ego is actor 0 with role=ego and sits at its own local origin ------
    ok_role = all(d["role_ids"][0] == 1 and (d["role_ids"][1:] == 0).all() for d in ds)
    ok_ego0 = all(abs(float(d["neighbor_pos"][0, 0].abs().max())) < 1e-4 for d in ds)
    check("ego is actor 0, role=ego, at its own local origin (design 4.1)",
          ok_role and ok_ego0)

    # 2 -- every actor is at the origin of its own frame ---------------------
    e = max(float(d["neighbor_pos"][i, i].abs().max()) for d in ds for i in range(d["n_focal"]))
    check("each actor maps to its own local origin", e < 1e-4, f"max |p_i^(i)| = {e:.2e} m")

    # 3 -- trajectory round-trip against the raw annotations -----------------
    worst = 0.0
    for s, d in zip(scenes[:a.n], ds):
        focal = d["focal"]
        for i in range(d["n_focal"]):
            Ti = _se2(d["pose_t"][i].numpy())
            for j in range(d["n_focal"]):
                for oi, o in enumerate(cfg.traj_offsets):
                    if d["neighbor_traj_mask"][i, j, oi] < 0.5:
                        continue
                    b = actor_box_global(s["frames"][o], focal[j])
                    p_glob = (Ti @ np.array([*d["neighbor_traj"][i, j, oi].numpy(), 1.0]))[:2]
                    worst = max(worst, float(np.linalg.norm(p_glob - b[:2])))
    check("tau_j^(i) round-trips to the real global annotation", worst < 1e-2,
          f"max error {worst:.4f} m")

    # 4 -- direct actor-frame rasterization agrees with CropWarp of a global BEV
    # (the learned-BEV path must use CropWarp; the oracle uses the exact raster)
    ious = []
    grange, ghw = (-49.75, 49.75, -49.75, 49.75), (200, 200)
    for s, d in zip(scenes[:12], ds[:12]):
        f0 = s["frames"][0]
        bg, gg, kg = _frame_scene(f0)
        bl_ego = _boxes_to_frame(bg, (f0["ego_t"][0], f0["ego_t"][1], f0["ego_yaw"]))
        B = rasterize_bev(bl_ego, gg, grange, ghw)
        ego_pose = np.array([f0["ego_t"][0], f0["ego_t"][1], f0["ego_yaw"]])
        for i in range(d["n_focal"]):
            p = d["pose_t"][i].numpy()
            local = _se2_inv(_se2(ego_pose)) @ _se2(p)
            xy = local[:2, 2]
            th = np.arctan2(local[1, 0], local[0, 0])
            if np.linalg.norm(xy) > 25:                    # keep the crop inside the global BEV
                continue
            crop = crop_warp_local_bev(B.unsqueeze(0),
                                       torch.tensor([[xy[0], xy[1], th]], dtype=torch.float32),
                                       grange, cfg.src_range, cfg.src_hw)[0, CH_DYN]
            direct = d["U_t"][i, CH_DYN]
            p_, t_ = (crop > 0.4).float(), (direct > 0.4).float()
            ious.append(float((p_ * t_).sum() / ((p_ + t_) > 0).float().sum().clamp_min(1)))
    check("CropWarp(global BEV) matches the direct actor-frame raster",
          np.mean(ious) > 0.75, f"mean IoU {np.mean(ious):.3f} over {len(ious)} crops")

    # 5 -- GT residual flow reconstructs the future occupancy ----------------
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float()
    iw, ig = [], []
    for d in ds:
        for h in cfg.horizons:
            v = d["valid"][h] > 0
            t = (d["occ_tgt"][h] > 0.5).float()
            pg = warp_occupancy(d["occ_src"], d["W_self"][h], tc, cfg.src_range,
                                d["flow_gt"][h].permute(0, 3, 1, 2))
            pa = warp_occupancy(d["occ_src"], d["W_self"][h], tc, cfg.src_range, None)

            def iou(p):
                p = (p > 0.5).float()
                return ((p * t).sum((-2, -1)) / ((p + t) > 0).float().sum((-2, -1)).clamp_min(1))[v]
            ig += iou(pg).tolist(); iw += iou(pa).tolist()
    check("GT residual flow beats the analytic warp by a wide margin",
          np.mean(ig) > np.mean(iw) + 0.15,
          f"analytic {np.mean(iw):.4f} -> GT-flow {np.mean(ig):.4f} (headroom {np.mean(ig)-np.mean(iw):+.4f})")

    # 6 -- static world content must carry zero GT residual ------------------
    # Only STRICTLY free cells (occupancy exactly 0) are static world; cells in the
    # anti-aliased boundary band (0 < occ <= 0.5) do belong to an agent and must
    # carry its residual. The residual leak measured here is the disagreement
    # between the instance-index raster (drawn at ss=1) and the occupancy raster
    # (ss=4) -- a sub-cell boundary effect, quantified rather than assumed away.
    n_free, n_leak = 0, 0
    for d in ds:
        for h in cfg.horizons:
            g = d["flow_gt"][h].norm(dim=-1)
            free = d["occ_tgt"][h] == 0
            n_free += int(free.sum())
            n_leak += int(((g > 1e-6) & free).sum())
    frac = n_leak / max(n_free, 1)
    check("strictly free cells carry zero GT residual (static world)", frac < 2e-3,
          f"{n_leak}/{n_free} = {100*frac:.3f}% leak (ss=1 index map vs ss=4 occupancy)")

    # 7 -- no future leakage: the state velocity is history-derived ----------
    bad = 0
    for s, d in zip(scenes[:a.n], ds):
        f0 = s["frames"][0]
        for i, key in enumerate(d["focal"]):
            if d["hist_mask"][i, -1] < 0.5:
                continue
            b_now = actor_box_global(f0, key)
            b_prev = actor_box_global(s["frames"][cfg.hist_offsets[-1]], key)
            v_hist = (b_now[:2] - b_prev[:2]) / (cfg.dt * abs(cfg.hist_offsets[-1]))
            c, s_ = np.cos(-f0["ego_yaw"]), np.sin(-f0["ego_yaw"])
            v_ego = np.array([[c, -s_], [s_, c]]) @ v_hist
            if np.linalg.norm(v_ego - d["states"][i, 3:5].numpy()) > 1e-2:
                bad += 1
    check("relation-feature velocity comes from the PAST, not from t+1", bad == 0,
          f"{bad} mismatches")

    # 8 -- per-step trajectory validity masks are real, not fabricated -------
    n_missing = sum(int((d["neighbor_traj_mask"] < 0.5).sum()) for d in ds)
    consistent = True
    for s, d in zip(scenes[:a.n], ds):
        for j, key in enumerate(d["focal"]):
            for oi, o in enumerate(cfg.traj_offsets):
                present = actor_box_global(s["frames"][o], key) is not None
                if bool(d["self_traj_mask"][j, oi] > 0.5) != present:
                    consistent = False
    check("per-step trajectory masks match actual annotation presence",
          consistent, f"{n_missing} masked-out steps in this sample")

    # 9 -- target excludes the focal's own box ------------------------------
    self_hit = []
    for d in ds:
        for h in cfg.horizons:
            centre = d["occ_tgt"][h][:, cfg.tgt_hw[0] // 2 - 1:cfg.tgt_hw[0] // 2 + 1,
                                     cfg.tgt_hw[1] // 2 - 1:cfg.tgt_hw[1] // 2 + 1]
            self_hit.append(float(centre.mean()))
    check("focal's own box is excluded from its target", np.mean(self_hit) < 0.15,
          f"mean occupancy at the target origin = {np.mean(self_hit):.3f}")

    # 10 -- train/val caches are scene-disjoint ------------------------------
    if os.path.exists(a.train_cache):
        tr = pickle.load(open(a.train_cache, "rb"))
        s_tr = {s["scene_token"] for s in tr["scenes"]}
        s_va = {s["scene_token"] for s in scenes}
        check("train/val caches are nuScenes-scene disjoint", len(s_tr & s_va) == 0,
              f"{len(s_tr)} train scenes, {len(s_va)} val scenes, {len(s_tr & s_va)} shared")

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", ", ".join(FAIL))
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":

    main()
