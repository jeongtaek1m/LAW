"""Re-evaluate trained v6 checkpoints and compare arms on identical samples.

Kept separate from :mod:`.train_v6` so the reported statistics can be revised
without retraining, and so every arm is scored by ONE code path on ONE sample set
with ONE set of deterministic perturbations.

Statistics: paired differences bootstrapped over nuScenes DRIVING SCENES. The
keyframes of a 20 s scene are near-duplicates, so resampling keyframes (as the v1
analysis did) treats ~40 correlated samples as independent and shrinks every
interval by roughly sqrt(40).

Run::

    python projects/mmdet3d_plugin/agent_world/eval_v6.py \
        --ckpt work_dirs/agentwm/v6/full/ckpt.pth work_dirs/agentwm/v6/selftraj/ckpt.pth \
        --val data/agent_world_oracle/v2_val.pkl --out work_dirs/agentwm/v6/report.txt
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

from agent_world.oracle_dataset_v2 import SceneCfg
from agent_world.train_v6 import SceneDataset, WMSystem, collate, evaluate, summarize


def boot_scene(v, sid, n=4000, seed=0):
    uniq = np.unique(sid)
    by = {u: np.where(sid == u)[0] for u in uniq}
    rng = np.random.RandomState(seed)
    ms = [v[np.concatenate([by[u] for u in rng.choice(uniq, len(uniq), True)])].mean()
          for _ in range(n)]
    return float(v.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))


def fmt(m, lo, hi):
    return f"{m:+.4f} [{lo:+.4f},{hi:+.4f}]" + ("*" if lo > 0 else ("-" if hi < 0 else " "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--limit-val", type=int, default=900)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="work_dirs/agentwm/v6/report.txt")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w")

    per_arm = {}
    for ck in args.ckpt:
        blob = torch.load(ck, map_location="cpu")
        a = blob["args"]
        tag = a.get("tag") or os.path.basename(os.path.dirname(ck))
        cfg = SceneCfg(rel_velocity=a.get("rel_velocity", False),
                       build_global=a.get("frame", "agent") == "global")
        ds = SceneDataset(args.val, cfg, args.limit_val)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        collate_fn=collate, pin_memory=True)
        sys_ = WMSystem(cfg, a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                        use_class_adapter=not a["no_class_adapter"],
                        use_neighbor_traj=not a["no_neighbor_traj"],
                        use_self_traj=not a["no_self_traj"],
                        use_occ_dec=not a["no_occ_dec"],
                        frame=a.get("frame", "agent"),
                        separate=a.get("separate", "none")).to(device)
        sys_.load_state_dict(blob["model"])
        rows = evaluate(sys_, dl, cfg, device)
        summarize(rows, cfg, f"ARM {tag}  ({ck})", fh)
        per_arm[tag] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        json.dump(rows, open(os.path.join(os.path.dirname(ck), "eval_rows_v2.json"), "w"))
        del sys_
        torch.cuda.empty_cache()

    if len(per_arm) > 1:
        base = "full" if "full" in per_arm else list(per_arm)[0]
        b = per_arm[base]
        head = (f"\n{'='*94}\nCROSS-ARM PAIRED COMPARISON vs '{base}' (same samples, same perturbations)\n"
                f"{'='*94}\n{'arm':<14}{'IoU':>8}{'EPEcond':>9}"
                f"{'   d_IoU vs base (95% CI)':>30}{'   d_EPEcond vs base':>28}")
        print(head, flush=True); fh.write(head + "\n")
        for tag, a in per_arm.items():
            n = min(len(a["iou_correct"]), len(b["iou_correct"]))
            assert np.array_equal(a["scene"][:n], b["scene"][:n]), f"{tag} rows not aligned"
            d_iou = a["iou_correct"][:n] - b["iou_correct"][:n]
            d_epe = b["epecond_correct"][:n] - a["epecond_correct"][:n]   # +ve = arm better
            ln = (f"{tag:<14}{a['iou_correct'].mean():>8.4f}{a['epecond_correct'].mean():>9.4f}"
                  f"   {fmt(*boot_scene(d_iou, a['sid'][:n])):>27}"
                  f"   {fmt(*boot_scene(d_epe, a['sid'][:n])):>25}")
            print(ln, flush=True); fh.write(ln + "\n")
        tail = "\n* = 95% CI strictly > 0 (arm better than base);  - = strictly < 0"
        print(tail, flush=True); fh.write(tail + "\n")
    fh.close()
    print(f"\nreport -> {args.out}")


if __name__ == "__main__":
    main()
