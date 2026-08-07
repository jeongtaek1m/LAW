"""Re-evaluate saved E2E checkpoints on a given oracle cache, with scene bootstrap.

Separated from training because the training runs used the stride-2 val cache
(2437 keyframes, 47.6% of the benchmark's fut_valid set). Evaluating the same
checkpoints on the stride-1 cache (4819, 94.1%) makes the numbers comparable
without retraining, and dumps per-sample metrics so arm differences get
scene-clustered confidence intervals rather than bare point estimates.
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

from agent_world.oracle_dataset_v2 import _cell_centres
from agent_world.plan_s5 import PlanningMetric, _Boxes, stp3_metrics
from agent_world.stage5_data import WINDOWS
from agent_world.train_e2e_v7 import (E2EDataset, Planner, N_PLAN, actor_to_lidar,
                                      collate_e2e, pooled_wm)
from agent_world.train_e2e_image_data import E2EImageDataset, collate_img
from agent_world.train_v6 import WMSystem, _decode, _iou


@torch.no_grad()
def evaluate(ckpt_dir, ds, dl, cfg, wm_args, device, shuffle_latents=False,
             image=False, law_cfg=None):
    ck = torch.load(os.path.join(ckpt_dir, "ckpt.pth"), map_location="cpu")
    arm = ck["args"]["arm"]
    if image:
        return arm, _eval_image(ck, arm, ds, dl, cfg, device, law_cfg)
    use_wm = arm != "traj"
    a = wm_args
    wm = WMSystem(cfg, a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                  use_class_adapter=not a["no_class_adapter"],
                  use_neighbor_traj=not a["no_neighbor_traj"],
                  use_self_traj=not a["no_self_traj"],
                  use_occ_dec=not a["no_occ_dec"]).to(device).eval()
    wm.load_state_dict(ck["wm"])
    pl = Planner(cfg, a["hidden"], use_wm=use_wm).to(device).eval()
    pl.load_state_dict(ck["planner"])

    pm = PlanningMetric()
    rows = []
    for b in dl:
        meta = b.pop("_meta")
        bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        if use_wm:
            out = wm(bd)
            f = pooled_wm(out, cfg, bd)
            if shuffle_latents:
                f = f.roll(1, dims=0)
        else:
            out, f = None, torch.zeros(*bd["class_ids"].shape, len(cfg.horizons),
                                       a["hidden"], device=device)
        pred = pl(bd["self_traj"][:, 0], bd, f.float())
        lid = actor_to_lidar(pred[:, :N_PLAN].float(), bd["b_actor"], bd["to_lidar"]).cpu()
        iou = None
        if out is not None:
            tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
            iou = float(np.mean([
                float(_iou(_decode(wm, wm.occ_dec, out, bd, h, cfg, tc)[0][:, 0].sigmoid(),
                           bd[f"occ_tgt_{h}"].flatten(0, 1)).mean()) for h in cfg.horizons]))
        for s in range(lid.shape[0]):
            if b["fut_valid"][s] < 0.5:
                continue
            seg, ped = pm.get_label(_Boxes(torch.from_numpy(meta[s]["boxes9"])),
                                    torch.from_numpy(meta[s]["feats"])[None])
            occ = torch.logical_or(seg, ped)
            m = stp3_metrics(pm, lid[s], b["gt_plan"][s].cumsum(0), occ)
            rows.append(dict(idx=int(b["idx"][s]), scene=ds.scene_ids[int(b["idx"][s])],
                             iou=iou, **m))
    return arm, rows


@torch.no_grad()
def _eval_image(ck, arm, ds, dl, cfg, device, law_cfg):
    from agent_world.train_e2e_image import ImageE2E
    model = ImageE2E(law_cfg, None, cfg, use_wm=arm == "e2e_wm").to(device).eval()
    model.load_state_dict(ck["model"])
    pm = PlanningMetric()
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
    rows = []
    for b in dl:
        meta = b.pop("_meta")
        bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        pred, out, bb_ = model(bd)
        lid = actor_to_lidar(pred[:, :N_PLAN].float(), bd["b_actor"], bd["to_lidar"]).cpu()
        iou = None
        if out is not None:
            iou = float(np.mean([
                float(_iou(_decode(model.wm, model.wm.occ_dec, out, bb_, h, cfg,
                                   tc)[0][:, 0].sigmoid(),
                           bb_[f"occ_tgt_{h}"].flatten(0, 1)).mean())
                for h in cfg.horizons]))
        for s in range(lid.shape[0]):
            if b["fut_valid"][s] < 0.5:
                continue
            seg, ped = pm.get_label(_Boxes(torch.from_numpy(meta[s]["boxes9"])),
                                    torch.from_numpy(meta[s]["feats"])[None])
            occ = torch.logical_or(seg, ped)
            m = stp3_metrics(pm, lid[s], b["gt_plan"][s].cumsum(0), occ)
            rows.append(dict(idx=int(b["idx"][s]), scene=ds.scene_ids[int(b["idx"][s])],
                             iou=iou, **m))
    return rows


L2K = [f"L2_{i}s" for i in (1, 2, 3)]
CK = [f"box_col_{i}s" for i in (1, 2, 3)]


def boot(rows, base, n=4000, seed=0):
    """Paired scene-cluster bootstrap of (arm - control), in metric units."""
    b0 = {r["idx"]: r for r in base}
    by = {}
    for r in rows:
        if r["idx"] not in b0:
            continue
        o = b0[r["idx"]]
        by.setdefault(r["scene"], []).append(
            (np.mean([r[k] - o[k] for k in L2K]), np.mean([r[k] - o[k] for k in CK])))
    keys = list(by)
    d = np.array([np.mean([x[0] for x in by[k]] or [0]) for k in keys])
    c = np.array([np.mean([x[1] for x in by[k]] or [0]) for k in keys])
    w = np.array([len(by[k]) for k in keys], float)
    rng = np.random.RandomState(seed)
    D = np.empty((n, 2))
    for i in range(n):
        j = rng.randint(0, len(keys), len(keys))
        D[i] = [np.average(d[j], weights=w[j]), np.average(c[j], weights=w[j])]
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
    return (np.average(d, weights=w), lo[0], hi[0],
            np.average(c, weights=w), lo[1], hi[1], len(keys))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="checkpoint dirs")
    ap.add_argument("--control", default=None, help="dir to use as the paired control")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val_full.pkl")
    ap.add_argument("--vad-pkl", default="data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
    ap.add_argument("--pred", default=None)
    ap.add_argument("--wm-ckpt", default="work_dirs/agentwm/stage5/s5c_gtraster/ckpt.pth")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--image", action="store_true",
                    help="the runs are image-input models (cameras -> BEV -> WM -> plan)")
    ap.add_argument("--law-cfg", default="projects/configs/law/default.py")
    ap.add_argument("--out", default="work_dirs/agentwm/main/eval_full.json")
    args = ap.parse_args()

    a = torch.load(args.wm_ckpt, map_location="cpu")["args"]
    cfg = WINDOWS[a.get("window", "fwd")](rel_velocity=a.get("rel_velocity", False))
    if args.image:
        ds = E2EImageDataset(args.val, args.vad_pkl, cfg, -1, args.pred)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_img, pin_memory=True)
    else:
        ds = E2EDataset(args.val, args.vad_pkl, cfg, -1, args.pred)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, collate_fn=collate_e2e, pin_memory=True)
    print(f"val keyframes: {len(ds)}  (cache {args.val})", flush=True)

    res = {}
    for d in args.runs:
        arm, rows = evaluate(d, ds, dl, cfg, a, args.device,
                             image=args.image, law_cfg=args.law_cfg)
        res[d] = dict(arm=arm, rows=rows)
        l2 = np.mean([[r[k] for k in L2K] for r in rows], 0)
        col = 100 * np.mean([[r[k] for k in CK] for r in rows], 0)
        iou = np.mean([r["iou"] for r in rows if r["iou"] is not None]) if any(
            r["iou"] is not None for r in rows) else -1
        print(f"{os.path.basename(d):<10} n={len(rows):<5} "
              f"L2 {l2[0]:.3f}/{l2[1]:.3f}/{l2[2]:.3f} (avg {l2.mean():.3f})  "
              f"col {col[0]:.3f}/{col[1]:.3f}/{col[2]:.3f} (avg {col.mean():.3f})  "
              f"wm_iou {iou:.4f}", flush=True)

    if args.control and args.control in res:
        base = res[args.control]["rows"]
        print(f"\npaired scene-cluster bootstrap vs {os.path.basename(args.control)}:")
        for d in args.runs:
            if d == args.control:
                continue
            dl2, l2lo, l2hi, dc, clo, chi, ns = boot(res[d]["rows"], base)
            print(f"  {os.path.basename(d):<10} dL2 {dl2:+.3f} [{l2lo:+.3f},{l2hi:+.3f}] m"
                  f"   dCol {100*dc:+.3f} [{100*clo:+.3f},{100*chi:+.3f}] %   ({ns} scenes)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({k: v["rows"] for k, v in res.items()}, open(args.out, "w"))
    print(f"\nper-sample metrics -> {args.out}")


if __name__ == "__main__":
    main()
