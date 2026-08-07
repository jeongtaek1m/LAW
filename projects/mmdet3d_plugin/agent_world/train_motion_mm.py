"""Train the multi-modal joint motion predictor and dump K sampled scene futures.

Reports minADE_K alongside meanADE: if the modes have collapsed onto one another
minADE ~= meanADE and the "K worlds" downstream would all be the same world, which
would make the whole stochastic layer decorative. That check is the point.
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
from torch.utils.data import DataLoader

from agent_world.motion_mm_v8 import MotionMMV8, wta_loss
from agent_world.oracle_dataset_v2 import SceneCfg
from agent_world.train_motion_v6 import own_state
from agent_world.train_v6 import SceneDataset, collate


def run(model, dl, cfg, device, opt=None, sched=None, scaler=None):
    train = opt is not None
    model.train(train)
    tot, nb = {}, 0
    for b in dl:
        bd = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
              for k, v in b.items()}
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            traj, logits = model(bd["U_t"].float(), bd["hist_traj"], bd["hist_mask"],
                                 own_state(bd), bd["class_ids"], bd["role_ids"],
                                 bd["neighbor_pos"], bd["relation_feats"],
                                 cfg.src_range, actor_mask=bd["actor_mask"])
            loss, logs = wta_loss(traj, logits, bd["self_traj"],
                                  bd["self_traj_mask"], bd["actor_mask"].float())
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
        for k, v in logs.items():
            tot[k] = tot.get(k, 0.0) + v
        nb += 1
    return {k: v / max(nb, 1) for k, v in tot.items()}


@torch.no_grad()
def dump(model, ds, cfg, device, out_path, batch=16, workers=8):
    """K sampled scene futures per keyframe -> npz keyed by dataset index."""
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                    collate_fn=collate, pin_memory=True)
    model.eval()
    preds, probs = {}, {}
    for b in dl:
        bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        traj, logits = model(bd["U_t"].float(), bd["hist_traj"], bd["hist_mask"],
                             own_state(bd), bd["class_ids"], bd["role_ids"],
                             bd["neighbor_pos"], bd["relation_feats"], cfg.src_range,
                             actor_mask=bd["actor_mask"])
        p = torch.softmax(logits, -1).cpu()
        traj = traj.cpu()
        for s in range(traj.shape[0]):
            n = int(b["actor_mask"][s].sum())
            preds[str(int(b["idx"][s]))] = traj[s, :, :n].numpy().astype(np.float32)
            probs[f"p{int(b['idx'][s])}"] = p[s].numpy().astype(np.float32)
    np.savez_compressed(out_path, **preds, **probs)
    print(f"dumped {len(preds)} keyframes x {model.n_modes} modes -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val_eval.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit-val", type=int, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = args.device

    cfg = SceneCfg(rel_velocity=True)              # motion may use history-derived velocity
    tr = SceneDataset(args.train, cfg)
    va = SceneDataset(args.val, cfg, args.limit_val)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, drop_last=True)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True)

    model = MotionMMV8(traj_len=len(cfg.traj_offsets), hist_len=len(cfg.hist_offsets),
                       n_modes=args.modes).to(dev)
    print(f"modes={args.modes} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"train={len(tr)} val={len(va)}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(dl_tr)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.cuda.amp.GradScaler()

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tr_l = run(model, dl_tr, cfg, dev, opt, sched, scaler)
        va_l = run(model, dl_va, cfg, dev)
        print(f"ep {ep:3d}/{args.epochs} train reg {tr_l['reg']:.3f} | "
              f"val minADE_{args.modes} {va_l['minADE']:.3f} meanADE {va_l['meanADE']:.3f} "
              f"(spread {va_l['meanADE']-va_l['minADE']:.3f}) | {time.time()-t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "args": vars(args)},
               os.path.join(args.out, "ckpt.pth"))
    json.dump(va_l, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

    full = SceneDataset(args.val, cfg, -1)
    dump(model, full, cfg, dev, os.path.join(args.out, "modes_val.npz"),
         batch=args.batch, workers=args.workers)
    dump(model, tr, cfg, dev, os.path.join(args.out, "modes_train.npz"),
         batch=args.batch, workers=args.workers)


if __name__ == "__main__":
    main()
