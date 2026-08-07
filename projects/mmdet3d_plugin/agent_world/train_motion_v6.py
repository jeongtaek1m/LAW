"""Train the Stage-3 motion predictor, report ADE/FDE, dump predictions for the WM.

The dumped predictions (own-frame, per focal actor, keyed by keyframe index) are
what `train_v6.py --traj-source {pred,sched}` consumes for the design's Stage-3
scheduled-conditioning experiments.

Run::

    python projects/mmdet3d_plugin/agent_world/train_motion_v6.py \
        --out work_dirs/agentwm/v6/motion --epochs 15 --device cuda:0
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agent_world.motion_v6 import MotionPredictorV6
from agent_world.oracle_dataset_v2 import SceneCfg
from agent_world.train_v6 import SceneDataset, collate

CLASS_NAMES = ["vehicle", "pedestrian", "cyclist"]
CLASS_W = torch.tensor([1.0, 2.0, 4.0])          # design 12.3 class weights (imbalance)


def own_state(b):
    """[speed, vx, vy, l, w, hist_valid] in each actor's OWN frame, from the past only."""
    yaw = b["states"][..., 2]
    v_ego = b["states"][..., 3:5]
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    v_own = torch.stack([c * v_ego[..., 0] - s * v_ego[..., 1],
                         s * v_ego[..., 0] + c * v_ego[..., 1]], -1)
    return torch.cat([v_own.norm(dim=-1, keepdim=True), v_own, b["size_lw"],
                      b["hist_mask"][..., -1:]], -1)


def run_epoch(model, dl, cfg, device, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    tot, nb = 0.0, 0
    metrics = {c: {"ade": [], "fde": []} for c in range(3)}
    role_m = {r: {"ade": [], "fde": []} for r in range(2)}
    cw = CLASS_W.to(device)
    for b in dl:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in b.items()}
        with torch.set_grad_enabled(train):
            pred = model(b["U_t"].float(), b["hist_traj"], b["hist_mask"], own_state(b),
                         b["class_ids"], b["role_ids"], b["neighbor_pos"],
                         b["relation_feats"], cfg.src_range, actor_mask=b["actor_mask"])
            m = b["self_traj_mask"] * b["actor_mask"][..., None].float()
            err = F.smooth_l1_loss(pred, b["self_traj"], beta=0.5, reduction="none").sum(-1)
            w = m * cw[b["class_ids"]][..., None]
            loss = (err * w).sum() / w.sum().clamp_min(1.0)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        tot += float(loss.detach()); nb += 1
        if not train:
            d = (pred - b["self_traj"]).norm(dim=-1)                      # (B,A,T)
            ade = (d * m).sum(-1) / m.sum(-1).clamp_min(1)
            has = m.sum(-1) > 0
            last = (m * torch.arange(1, d.shape[-1] + 1, device=device)).argmax(-1)
            fde = d.gather(-1, last[..., None])[..., 0]
            for c in range(3):
                sel = has & (b["class_ids"] == c) & (b["role_ids"] == 0)
                metrics[c]["ade"] += ade[sel].tolist(); metrics[c]["fde"] += fde[sel].tolist()
            sel = has & (b["role_ids"] == 1)
            role_m[1]["ade"] += ade[sel].tolist(); role_m[1]["fde"] += fde[sel].tolist()
    return tot / max(nb, 1), metrics, role_m


@torch.no_grad()
def dump_predictions(model, ds, cfg, device, out_path, batch=16, workers=8):
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                    collate_fn=collate, pin_memory=True)
    model.eval()
    preds = {}
    for b in dl:
        bd = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
              for k, v in b.items()}
        p = model(bd["U_t"].float(), bd["hist_traj"], bd["hist_mask"], own_state(bd),
                  bd["class_ids"], bd["role_ids"], bd["neighbor_pos"],
                  bd["relation_feats"], cfg.src_range, actor_mask=bd["actor_mask"]).cpu()
        for s in range(p.shape[0]):
            n = int(b["actor_mask"][s].sum())
            preds[str(int(b["idx"][s]))] = p[s, :n].numpy().astype(np.float32)
    np.savez_compressed(out_path, **preds)
    print(f"dumped {len(preds)} keyframe predictions -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=900)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    # motion prediction legitimately uses history-derived relative velocity
    cfg = SceneCfg(rel_velocity=True)
    tr = SceneDataset(args.train, cfg)
    va = SceneDataset(args.val, cfg, args.limit_val)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, drop_last=True,
                       persistent_workers=True)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, persistent_workers=True)

    model = MotionPredictorV6(traj_len=len(cfg.traj_offsets),
                              hist_len=len(cfg.hist_offsets)).to(device)
    print(f"motion predictor params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"train={len(tr)} val={len(va)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(dl_tr)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm
        else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(steps - warm, 1))))

    t0 = time.time()
    for ep in range(args.epochs):
        loss, _, _ = run_epoch(model, dl_tr, cfg, device, opt, sched)
        msg = f"ep {ep+1:>3}/{args.epochs} loss {loss:.4f} | {time.time()-t0:.0f}s"
        if (ep + 1) % 5 == 0 or ep + 1 == args.epochs:
            _, mets, roles = run_epoch(model, dl_va, cfg, device)
            parts = [f"{CLASS_NAMES[c]} ADE {np.mean(mets[c]['ade']):.3f} "
                     f"FDE {np.mean(mets[c]['fde']):.3f} (n={len(mets[c]['ade'])})"
                     for c in range(3) if mets[c]["ade"]]
            parts.append(f"ego ADE {np.mean(roles[1]['ade']):.3f} FDE {np.mean(roles[1]['fde']):.3f}")
            msg += "\n     val: " + " | ".join(parts)
        print(msg, flush=True)

    torch.save({"model": model.state_dict(), "args": vars(args)},
               os.path.join(args.out, "ckpt.pth"))
    _, mets, roles = run_epoch(model, dl_va, cfg, device)
    summary = {CLASS_NAMES[c]: dict(ade=float(np.mean(mets[c]["ade"])),
                                    fde=float(np.mean(mets[c]["fde"])),
                                    n=len(mets[c]["ade"])) for c in range(3) if mets[c]["ade"]}
    summary["ego"] = dict(ade=float(np.mean(roles[1]["ade"])),
                          fde=float(np.mean(roles[1]["fde"])), n=len(roles[1]["ade"]))
    json.dump(summary, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print("final val:", json.dumps(summary, indent=2), flush=True)

    # dump predictions for BOTH splits (train needed for scheduled conditioning)
    dump_predictions(model, va, cfg, device, os.path.join(args.out, "pred_val.npz"),
                     args.batch, args.workers)
    dump_predictions(model, tr, cfg, device, os.path.join(args.out, "pred_train.npz"),
                     args.batch, args.workers)


if __name__ == "__main__":
    main()
