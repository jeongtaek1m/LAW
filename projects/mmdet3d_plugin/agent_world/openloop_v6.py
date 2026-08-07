"""Open-loop planning-utility evaluation of the oracle world model (design Q5 precursor).

The WM is not wired into a planner yet (Priority 5), so this is the WoTE-style
open-loop test of whether the *imagined future* is useful for driving decisions:

  1. Generate a kinematic fan of candidate ego trajectories (accel x yaw-rate,
     rolled out from the ego's PAST-derived speed).
  2. Condition the world model on each candidate as the ego's own plan (the ego is
     actor 0; neighbours keep their GT plans -- standard non-reactive open loop).
  3. Predict the occupancy of the ego's local future world and score each
     candidate by the predicted occupancy under the ego's swept footprint.
  4. Score the SAME candidate set with
        static     -- world frozen at t (what you get with NO world model)
        gt-future  -- the real future scene (oracle ceiling)
     and label each candidate's TRUE collision from the real future annotations.

Metrics:
  * per-scene ranking AUC -- does the cost order colliding above safe candidates?
  * policy collision rate -- argmin-cost pick, and a drive-but-don't-hit policy
    (most progress among candidates with cost below a threshold)
  * open-loop L2 of the picked candidate vs the GT ego trajectory, with the
    vocabulary floor (min L2 achievable within the fan) for calibration.

Run::

    python projects/mmdet3d_plugin/agent_world/openloop_v6.py \
        --ckpt work_dirs/agentwm/v6/full/ckpt.pth --limit-val 300 --device cuda:0
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from agent_world.oracle_dataset_v2 import SceneCfg, _boxes_to_frame, _cell_centres
from agent_world.rasterizer_v2 import N_CLASSES, _fill_boxes
from agent_world.train_v6 import SceneDataset, WMSystem, collate
from agent_world.world_model_v3 import analytic_source, sample_field, warp_occupancy

EGO_L, EGO_W = 4.084, 1.730
MARGIN = 0.25                       # safety margin around the footprint (m)
SAFE_COST = 0.02                    # admissibility threshold for the progress policy
COLLIDE_CELLS = 1.0                 # >1 raster cell of true overlap = collision
ACCELS = [-4.0, -2.0, 0.0, 1.0, 2.0]
YAWRATES = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4]


def candidate_fan(v0: float, n_steps: int, dt: float) -> np.ndarray:
    """Unicycle rollouts (K, T, 3) = (x, y, yaw) in the ego frame at t."""
    out = []
    for a in ACCELS:
        for w in YAWRATES:
            x = y = yaw = 0.0
            v = v0
            traj = []
            for _ in range(n_steps):
                v = max(v + a * dt, 0.0)
                yaw += w * dt
                x += v * dt * np.cos(yaw)
                y += v * dt * np.sin(yaw)
                traj.append([x, y, yaw])
            out.append(traj)
    return np.array(out, np.float64)


def se2_batch(poses: torch.Tensor) -> torch.Tensor:
    """(..., 3) = (x, y, yaw) -> (..., 3, 3): candidate future frame -> current frame."""
    x, y, yaw = poses[..., 0], poses[..., 1], poses[..., 2]
    c, s = torch.cos(yaw), torch.sin(yaw)
    o, l = torch.zeros_like(x), torch.ones_like(x)
    return torch.stack([torch.stack([c, -s, x], -1),
                        torch.stack([s, c, y], -1),
                        torch.stack([o, o, l], -1)], -2)


@torch.no_grad()
def ego_forward(sys_, b, cand_xy):
    """WM forward with the ego (actor 0) as the only focal frame, its plan replaced.

    ``cand_xy``: (B, T, 2) per-scene candidate positions in the ego frame at t.
    The candidate enters BOTH the FiLM self-condition and the ego row of the
    shared memory -- every path that could carry the ego plan carries it.
    """
    B = b["class_ids"].shape[0]
    ct = cand_xy.to(b["self_traj"].dtype)
    nt = b["neighbor_traj"][:, :1].clone()
    nt[:, 0, 0] = ct
    nm = b["neighbor_traj_mask"][:, :1].clone()
    nm[:, 0, 0] = 1.0
    zero = torch.zeros_like(b["class_ids"][:, :1])
    return sys_.wm(
        b["U_t"].float()[:, :1], ct[:, None], nt, b["neighbor_pos"][:, :1],
        b["class_ids"][:, :1], b["relation_feats"][:, :1], sys_.cfg.src_range,
        role_ids=b["role_ids"][:, :1],
        self_traj_mask=torch.ones_like(b["self_traj_mask"][:, :1]),
        neighbor_traj_mask=nm,
        hist_traj=b["hist_traj"][:, :1], hist_mask=b["hist_mask"][:, :1],
        actor_mask=b["actor_mask"],
        mem_class_ids=b["class_ids"], mem_role_ids=b["role_ids"], self_index=zero)


def gt_future_occ(scene, cand_pose_h, horizon, cfg):
    """GT dynamic boxes at t+h rasterized in the CANDIDATE's future frame.

    Returns ``(all_agents, moving_agents)`` rasters (Ht, Wt). ``moving`` = agents
    displaced > 1 m between t and t+h -- collisions with these are exactly the
    ones a frozen-world cost cannot foresee, i.e. where a world model can matter.
    """
    fh = scene["frames"][horizon]
    f0 = scene["frames"][0]
    boxes, groups = fh["boxes"].astype(np.float64), fh["groups"]
    keep = groups < N_CLASSES
    zero = np.zeros(cfg.tgt_hw, np.float32)
    if not keep.any():
        return zero, zero
    idx0 = {int(t): i for i, t in enumerate(f0["inst"])}
    disp = np.zeros(len(boxes))
    for j, t in enumerate(fh["inst"]):
        i0 = idx0.get(int(t))
        if i0 is not None:
            disp[j] = np.linalg.norm(boxes[j, :2] - f0["boxes"][i0, :2].astype(np.float64))
        else:
            disp[j] = 2.0                       # appeared after t: unforecastable too
    ex, ey, eyaw = f0["ego_t"][0], f0["ego_t"][1], f0["ego_yaw"]
    cx, cy, cyaw = cand_pose_h
    gx = ex + cx * np.cos(eyaw) - cy * np.sin(eyaw)
    gy = ey + cx * np.sin(eyaw) + cy * np.cos(eyaw)
    bl = _boxes_to_frame(boxes, (gx, gy, eyaw + cyaw))
    near = np.linalg.norm(bl[:, :2], axis=1) < 45.0
    sel = keep & near
    mov = sel & (disp > 1.0)
    return (_fill_boxes(cfg.tgt_hw, cfg.tgt_range, bl[sel]),
            _fill_boxes(cfg.tgt_hw, cfg.tgt_range, bl[mov]) if mov.any() else zero)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="work_dirs/agentwm/v6/full/ckpt.pth")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--pred-val", default=None,
                    help="condition the WM on PREDICTED neighbour plans (deployment mode)")
    ap.add_argument("--limit-val", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dirs/agentwm/v6/openloop.txt")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    cfg = SceneCfg(rel_velocity=a.get("rel_velocity", False))
    sys_ = WMSystem(cfg, a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                    use_class_adapter=not a["no_class_adapter"],
                    use_neighbor_traj=not a["no_neighbor_traj"],
                    use_self_traj=not a["no_self_traj"],
                    use_occ_dec=not a["no_occ_dec"],
                    frame=a.get("frame", "agent"),
                    separate=a.get("separate", "none")).to(device).eval()
    sys_.load_state_dict(ck["model"])

    # 'sched' source carries BOTH GT and predicted trajectories: the WM is
    # conditioned on the predicted ones (deployment mode) while GT stays
    # available for the L2 reference and the labels.
    ds = SceneDataset(args.val, cfg, args.limit_val,
                      pred_path=args.pred_val,
                      traj_source="sched" if args.pred_val else "gt")
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                    collate_fn=collate, pin_memory=True)
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
    fp = ((tc[..., 0].abs() <= EGO_L / 2 + MARGIN) &
          (tc[..., 1].abs() <= EGO_W / 2 + MARGIN)).float()
    fp_n = fp.sum().clamp_min(1)
    n_steps = len(cfg.traj_offsets)
    K = len(ACCELS) * len(YAWRATES)
    h_idx = {h: i - 1 for i, h in enumerate(cfg.traj_offsets, 1)}   # offset -> step index

    per_scene = []
    for b in dl:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in b.items()}
        if args.pred_val:                                    # deployment: WM sees predicted plans
            b["neighbor_traj"] = b["pred_neighbor_traj"]
            b["neighbor_traj_mask"] = b["pred_neighbor_traj_mask"]
        B = b["class_ids"].shape[0]
        occ0 = b["occ_src"].float()[:, 0]                            # (B,Hs,Ws), self excluded

        # ego speed from its own PAST (position 0.5 s ago in its current frame)
        v0s = [float(b["hist_traj"][s, 0, -1].norm() / cfg.dt)
               if b["hist_mask"][s, 0, -1] > 0.5 else 0.0 for s in range(B)]
        fans = np.stack([candidate_fan(v0s[s], n_steps, cfg.dt) for s in range(B)])
        fans_t = torch.tensor(fans, dtype=torch.float32, device=device)   # (B,K,T,3)
        scenes = [ds.scenes[int(i)] for i in b["idx"]]

        # (B,K,H) costs per cost-model, plus labels and progress
        cost_wm = torch.zeros(B, K, len(cfg.horizons), device=device)
        cost_st = torch.zeros_like(cost_wm)
        cost_gt = torch.zeros_like(cost_wm)
        label = torch.zeros_like(cost_wm)
        label_mov = torch.zeros_like(cost_wm)

        for k in range(K):
            cand = fans_t[:, k]                                      # (B,T,3)
            out = ego_forward(sys_, b, cand[:, :, :2])
            for hi, h in enumerate(cfg.horizons):
                Wc = se2_batch(cand[:, h_idx[h]]).float()            # (B,3,3)
                field = sys_.flow_dec(out[h], out["_grid_hw"]).float()
                q = analytic_source(Wc, tc)
                res = sample_field(field, q, cfg.src_range)
                p_wm = warp_occupancy(occ0, Wc, tc, cfg.src_range, res)
                p_st = warp_occupancy(occ0, Wc, tc, cfg.src_range, None)
                cost_wm[:, k, hi] = (p_wm * fp).sum((-2, -1)) / fp_n
                cost_st[:, k, hi] = (p_st * fp).sum((-2, -1)) / fp_n
                for s in range(B):
                    g_all, g_mov = gt_future_occ(scenes[s], fans[s, k, h_idx[h]], h, cfg)
                    ov = (torch.from_numpy(g_all).to(device) * fp).sum()
                    ovm = (torch.from_numpy(g_mov).to(device) * fp).sum()
                    cost_gt[s, k, hi] = ov / fp_n
                    label[s, k, hi] = (ov > COLLIDE_CELLS).float()
                    label_mov[s, k, hi] = (ovm > COLLIDE_CELLS).float()

        # aggregate per scene
        prog = fans_t[:, :, -1, :2].norm(dim=-1)                     # (B,K) progress
        gt_traj = b["self_traj"][:, 0]                               # (B,T,2) GT ego plan
        l2_steps = [h_idx[h] for h in cfg.horizons]
        l2 = (fans_t[..., :2][:, :, l2_steps, :]
              - gt_traj[:, None, l2_steps, :]).norm(dim=-1).mean(-1)  # (B,K)

        for s in range(B):
            lab = label[s].amax(-1)                                  # (K,) any-horizon collision
            lab_m = label_mov[s].amax(-1)
            costs = dict(wm=cost_wm[s].mean(-1), static=cost_st[s].mean(-1),
                         gtfut=cost_gt[s].mean(-1))
            rec = dict(sid=int(b["sid"][s]), frac_collide=float(lab.mean()),
                       moving_scene=bool(lab_m.any()),               # a moving-agent collision exists
                       l2_floor=float(l2[s].min()))
            for nm, c in costs.items():
                # ranking AUC over (colliding, safe) pairs
                pos, neg = c[lab > 0.5], c[lab < 0.5]
                if len(pos) and len(neg):
                    auc = float((pos[:, None] > neg[None, :]).float().mean()
                                + 0.5 * (pos[:, None] == neg[None, :]).float().mean())
                    rec[f"auc_{nm}"] = auc
                # policy 1: safest (progress as an epsilon tie-break, else argmin
                # systematically picks the first index = hard-brake-left among the
                # many exactly-zero-cost candidates)
                ksel = int(torch.argmin(c - 1e-6 * prog[s]))
                rec[f"col_safest_{nm}"] = float(lab[ksel])
                rec[f"l2_safest_{nm}"] = float(l2[s, ksel])
                # policy 2: most progress among admissible candidates
                adm = c <= SAFE_COST
                ksel2 = int(torch.argmax(torch.where(adm, prog[s], torch.full_like(prog[s], -1e9)))) \
                    if bool(adm.any()) else int(torch.argmin(c))
                rec[f"col_drive_{nm}"] = float(lab[ksel2])
                rec[f"l2_drive_{nm}"] = float(l2[s, ksel2])
            # random policy reference
            rec["col_random"] = float(lab.mean())
            per_scene.append(rec)

    # ---------------- report ----------------
    def table(rows, title, e):
        def agg(key):
            v = [r[key] for r in rows if key in r]
            return (np.mean(v), len(v)) if v else (float("nan"), 0)
        e(f"\n--- {title}  ({len(rows)} scenes) ---")
        e(f"candidate set: {100*agg('frac_collide')[0]:.1f}% of candidates truly collide; "
          f"vocabulary L2 floor {agg('l2_floor')[0]:.3f} m")
        e(f"{'cost model':<14}{'rank AUC':>10}{'col% safest':>13}{'col% drive':>12}"
          f"{'L2 safest':>11}{'L2 drive':>10}")
        for nm, disp in [("static", "static(no WM)"), ("wm", "WORLD MODEL"),
                         ("gtfut", "GT future")]:
            e(f"{disp:<14}{agg(f'auc_{nm}')[0]:>10.3f}{100*agg(f'col_safest_{nm}')[0]:>12.1f}%"
              f"{100*agg(f'col_drive_{nm}')[0]:>11.1f}%"
              f"{agg(f'l2_safest_{nm}')[0]:>11.3f}{agg(f'l2_drive_{nm}')[0]:>10.3f}")
        e(f"{'random':<14}{'':>10}{100*agg('col_random')[0]:>12.1f}%")

    lines = []
    e = lines.append
    e("=" * 74)
    e(f"OPEN-LOOP PLANNING UTILITY  (WoTE-style candidate scoring, {len(per_scene)} scenes, "
      f"conditioning={'PREDICTED' if args.pred_val else 'GT'} neighbour plans)")
    e(f"ckpt: {args.ckpt}")
    e(f"fan: {len(ACCELS)} accels x {len(YAWRATES)} yaw-rates = {K} candidates, horizons 1/2/4 s")
    e("=" * 74)
    table(per_scene, "ALL scenes", e)
    mov = [r for r in per_scene if r.get("moving_scene")]
    table(mov, "MOVING-COLLISION scenes: some candidate hits an agent that MOVED >1 m "
               "(frozen-world cost cannot foresee these)", e)
    e("")
    e("AUC: P(cost(colliding) > cost(safe)) per scene, averaged where both exist.")
    e("col% safest: true collision rate of the argmin-cost candidate.")
    e("col% drive : most progress among candidates with cost <= "
      f"{SAFE_COST} (drive-but-don't-hit).")
    e("Caveats: non-reactive neighbours (GT plans), kinematic vocabulary, oracle")
    e("GT conditioning for neighbours -- this isolates the WM's utility, it is not")
    e("an E2E driving score.")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(txt + "\n")
    json.dump(per_scene, open(args.out.replace(".txt", "_rows.json"), "w"))
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
