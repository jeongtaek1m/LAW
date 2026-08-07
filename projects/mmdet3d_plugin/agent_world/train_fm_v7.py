"""Train + evaluate the feature-space FM world model (v7) on VAD features.

Evaluation follows FlowWM's best-of-N protocol grafted onto our diagnostics:

  * decode occupancy from every sampled future; report best-of-N IoU vs the GT
    future raster for N in {1, 4, 8, 16} -- a STOCHASTIC model improves with N,
    a collapsed one is flat (their AP_L(N) argument);
  * sample diversity = mean pairwise IoU-disagreement between samples;
  * the conditioning ladder (joint / ego / none) is evaluated on the SAME
    checkpoints' samples: more conditioning must mean lower entropy;
  * deterministic reference: the s5/s5b arm numbers from train_v6 on identical
    targets.

Run (after the stage-5 base extraction)::

    python projects/mmdet3d_plugin/agent_world/train_fm_v7.py \
        --vad-cache-train data/agent_world_stage5/vad_base_train \
        --vad-cache-val data/agent_world_stage5/vad_base_val \
        --cond-mode ego --out work_dirs/agentwm/stage5/fm_ego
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

from agent_world.fm_wm_v7 import FMWorldModel, euler_sample
from agent_world.stage5_data import Stage5Dataset, stage5_cfg
from agent_world.train_v6 import collate
from agent_world.world_model_v3 import OccDecoder


def build_loader(args, split, limit):
    cfg = stage5_cfg()
    ds = Stage5Dataset(
        getattr(args, "train" if split == "train" else "val"),
        getattr(args, f"vad_cache_{split}"), getattr(args, f"vad_pkl_{split}"),
        cfg, limit, future_feats=True)
    return cfg, ds, DataLoader(
        ds, batch_size=args.batch, shuffle=split == "train", num_workers=args.workers,
        collate_fn=collate, pin_memory=True, drop_last=split == "train",
        persistent_workers=args.workers > 0)


@torch.no_grad()
def evaluate_fm(model, occ_dec, dl, cfg, device, n_list=(1, 4, 8, 16), n_steps=25):
    model.eval()
    n_max = max(n_list)
    rows = []
    g = torch.Generator(device=device).manual_seed(0)
    for b in dl:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in b.items()}
        bsz, a = b["class_ids"].shape
        for hi, h in enumerate(model.horizons):
            vld = (b[f"fut_feat_valid_{h}"].flatten(0, 1)
                   * b["actor_mask"].flatten(0, 1).float()) > 0
            if not bool(vld.any()):
                continue
            samples = euler_sample(model, b, hi, n_samples=n_max, n_steps=n_steps,
                                   generator=g)                       # (S,BA,K,C)
            occ_t = b[f"occ_tgt_{h}"].float().flatten(0, 1)
            occs = []
            for s in range(n_max):
                logit = occ_dec(model.unstandardise(samples[s]), model.grid_hw)[:, 0]
                occs.append((logit.sigmoid() > 0.5).float())
            occs = torch.stack(occs)                                  # (S,BA,ht,wt)
            tgt = F.adaptive_max_pool2d(occ_t[:, None], occs.shape[-2:])[:, 0]
            t = (tgt > 0.5).float()
            inter = (occs * t[None]).sum((-2, -1))
            union = ((occs + t[None]) > 0).float().sum((-2, -1)).clamp_min(1)
            iou = inter / union                                       # (S,BA)
            div = []
            for i in range(min(n_max, 8)):
                for j in range(i + 1, min(n_max, 8)):
                    inter_ij = (occs[i] * occs[j]).sum((-2, -1))
                    uni_ij = ((occs[i] + occs[j]) > 0).float().sum((-2, -1)).clamp_min(1)
                    div.append(1 - inter_ij / uni_ij)
            div = torch.stack(div).mean(0)
            for k in torch.nonzero(vld)[:, 0].tolist():
                row = dict(scene=int(b["idx"][k // a]), sid=int(b["sid"][k // a]),
                           hor=h, diversity=float(div[k]))
                for n in n_list:
                    row[f"iou_best{n}"] = float(iou[:n, k].max())
                row["iou_mean"] = float(iou[:, k].mean())
                rows.append(row)
    return rows


def summarize_fm(rows, tag, fh=None):
    def emit(s):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    emit("\n" + "=" * 70)
    emit(f"FEATURE-SPACE FM WORLD MODEL -- {tag}   (n={len(rows)})")
    emit("=" * 70)
    ns = sorted(int(k[8:]) for k in arr if k.startswith("iou_best"))
    emit("best-of-N occupancy IoU (stochastic => monotone in N; collapsed => flat)")
    for n in ns:
        emit(f"  N={n:<3d}  {arr[f'iou_best{n}'].mean():.4f}")
    emit(f"  mean-over-samples IoU: {arr['iou_mean'].mean():.4f}")
    emit(f"  sample diversity (pairwise IoU-disagreement): {arr['diversity'].mean():.4f}")
    emit("per horizon (best-of-8):")
    for h in sorted(set(arr["hor"])):
        m = arr["hor"] == h
        emit(f"  {h * 0.5:.0f}s  best8 {arr['iou_best8'][m].mean():.4f}  "
             f"div {arr['diversity'][m].mean():.4f}")
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--vad-cache-train", required=True)
    ap.add_argument("--vad-cache-val", required=True)
    ap.add_argument("--vad-pkl-train",
                    default="data/nuscenes/vad_nuscenes_infos_temporal_train.pkl")
    ap.add_argument("--vad-pkl-val",
                    default="data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond-mode", default="ego", choices=["joint", "ego", "none"])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=-1)
    ap.add_argument("--limit-val", type=int, default=400)
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    cfg, tr_ds, dl_tr = build_loader(args, "train", args.limit_train)
    _, va_ds, dl_va = build_loader(args, "val", args.limit_val)

    model = FMWorldModel(in_channels=256, hidden=args.hidden, n_layers=args.layers,
                         horizons=tuple(cfg.horizons), traj_len=len(cfg.traj_offsets),
                         hist_len=len(cfg.hist_offsets),
                         cond_mode=args.cond_mode).to(device)
    occ_dec = OccDecoder(args.hidden, n_up=2).to(device)
    # decoder input = feature-scale tokens (C=256) -> its trunk expects `hidden`;
    # bridge with a 1x1 conv when C != hidden
    bridge = torch.nn.Conv2d(256, args.hidden, 1).to(device) if args.hidden != 256 \
        else torch.nn.Identity().to(device)

    def dec(x, grid_hw):
        """(N, C, h, w) feature-scale tokens -> occupancy logits via the trunk."""
        z = bridge(x)                                          # (N, hidden, h, w)
        return occ_dec(z.flatten(2).transpose(1, 2), grid_hw)

    params = list(model.parameters()) + list(occ_dec.parameters()) + \
        [p for p in bridge.parameters()]
    print(f"FM arm={args.tag or args.cond_mode} params="
          f"{sum(p.numel() for p in params) / 1e6:.2f}M train={len(tr_ds)} "
          f"val={len(va_ds)}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * max(len(dl_tr), 1)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm
        else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(steps - warm, 1))))

    t0 = time.time()
    fh = open(os.path.join(args.out, "train.log"), "a")
    for ep in range(args.epochs):
        model.train()
        agg, nb = {}, 0
        for b in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            loss, logs = model.fm_loss(b, occ_dec=dec)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            nb += 1
        msg = (f"ep {ep+1:>3}/{args.epochs} "
               + " ".join(f"{k} {v/max(nb,1):.4f}" for k, v in sorted(agg.items()))
               + f" | {time.time()-t0:.0f}s")
        print(msg, flush=True); fh.write(msg + "\n"); fh.flush()

    torch.save({"model": model.state_dict(), "occ_dec": occ_dec.state_dict(),
                "bridge": bridge.state_dict() if hasattr(bridge, "state_dict") else {},
                "args": vars(args)}, os.path.join(args.out, "ckpt.pth"))

    rows = evaluate_fm(model, dec, dl_va, cfg, device, n_steps=args.eval_steps)
    json.dump(rows, open(os.path.join(args.out, "eval_rows.json"), "w"))
    summarize_fm(rows, f"cond={args.cond_mode} seed={args.seed}", fh)
    fh.close()


if __name__ == "__main__":
    main()
