"""TRUE end-to-end: raw camera images -> BEV -> agent-centric world model -> plan.

Every earlier run in this project fed the world model either ground-truth rasters
or a frozen backbone's cached features. This one starts from the six nuScenes
camera images and keeps a single differentiable path all the way to the ego
trajectory, so gradients from the planning loss reach the image backbone.

  images (6 x 384 x 640)
    -> LAW's Swin-tiny backbone            (pretrained from ckpts/LAW.pth)
    -> GeometricBEVLift                    (lidar2img projection, verified to
                                            sub-cell accuracy in bev_lift.py)
    -> BEV (256 x 100 x 100) in the LIDAR frame over VAD's 30 x 60 m window
    -> per-actor canonical crops           (the design's agent-centric step)
    -> shared world model                  -> future occupancy / residual flow
    -> planner head                        -> ego trajectory

LAW is the backbone because it is the only one that demonstrably works on this
server: it reproduces its published planning numbers here, while the released VAD
checkpoints score detection mAP 0.000 through the upstream repo's own evaluator
(GT-as-prediction scores 0.946 on the same path, so that is the model, not the
harness). See STATUS.md, "Stage-5c corrections".

STILL GROUND TRUTH, and deliberately so: which actors exist and where their crops
are centred. Placing neighbour crops from images needs a detector, which this
backbone does not have; adding one is the next step, and until then the actor set
is an input, not a claim. Neighbour FUTURES are the Stage-3 predictor's, and the
planning target is the GT ego trajectory.

Arms::
    e2e_wm    images -> BEV -> world model -> planner        <- the claim
    e2e_base  images -> BEV -> planner, world model removed  <- the control
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import json
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agent_world.bev_lift import GeometricBEVLift
from agent_world.geometry import crop_warp_local_bev
from agent_world.oracle_dataset_v2 import _cell_centres, actor_box_global
from agent_world.stage5_data import WINDOWS
from agent_world.train_e2e_image_data import E2EImageDataset, collate_img, LIFT_RANGE
from agent_world.train_v6 import WMSystem, _decode, _iou, compute_losses
from agent_world.world_model_v3 import LocalEncoder
from agent_world.train_e2e_v7 import Planner, actor_to_lidar, pooled_wm, N_PLAN
from agent_world.plan_s5 import PlanningMetric, _Boxes, stp3_metrics


class ImageE2E(nn.Module):
    """The whole pipeline as one module so a single optimiser owns it."""

    def __init__(self, law_cfg, law_ckpt, cfg, hidden=192, use_wm=True, n_z=8):
        super().__init__()
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from mmdet3d.models import build_model
        import importlib
        importlib.import_module("projects.mmdet3d_plugin")
        c = Config.fromfile(law_cfg)
        law = build_model(c.model, test_cfg=c.get("test_cfg"))
        if law_ckpt:
            load_checkpoint(law, law_ckpt, map_location="cpu")
        self.backbone = law                      # only extract_feat is used
        self.lift = GeometricBEVLift(in_channels=256, out_channels=256,
                                     pc_range=LIFT_RANGE, bev_hw=(100, 100), n_z=n_z)
        self.wm = WMSystem(cfg, hidden, 4, 6, 8, in_channels=256) if use_wm else None
        # The control must still SEE the scene, or "with/without world model" would
        # also mean "with/without images" and the backbone would get no gradient at
        # all. It gets the PRESENT crop encoded to the same token count the world
        # model's future latents occupy, so the contrast is exactly
        # "imagined future" vs "observed present".
        self.present = None if use_wm else LocalEncoder(256, hidden, stride=8)
        self.planner = Planner(cfg, hidden, use_wm=True)
        self.cfg, self.use_wm, self.hidden = cfg, use_wm, hidden

    def forward(self, b):
        img = b["img"]                                            # (B,6,3,H,W)
        B = img.shape[0]
        metas = [dict(img_shape=b["img_shape"][i], lidar2img=b["lidar2img_list"][i])
                 for i in range(B)]
        feats = self.backbone.extract_feat(img=img, img_metas=metas)
        bev, _ = self.lift(feats[0], b["lidar2img"], b["img_hw"])  # (B,256,100,100)

        # agent-centric crops: one canonical local world per actor. crop_warp
        # takes a single BEV, so loop the (small) batch rather than reshaping.
        A = b["class_ids"].shape[1]
        U = torch.stack([crop_warp_local_bev(bev[i], b["pose_lidar"][i],
                                             LIFT_RANGE_XY, self.cfg.src_range,
                                             self.cfg.src_hw) for i in range(B)])
        b = dict(b, U_t=U)                                        # (B,A,256,h,w)
        out = None
        nh = len(self.cfg.horizons)
        if self.use_wm:
            out = self.wm(b)
            feats_wm = pooled_wm(out, self.cfg, b)
        else:
            tok, _ = self.present(U.reshape(B * A, U.shape[2], *self.cfg.src_hw).float())
            feats_wm = tok.mean(1).reshape(B, A, 1, self.hidden).expand(-1, -1, nh, -1)
        pred = self.planner(b["self_traj"][:, 0], b, feats_wm.float())
        return pred, out, b


LIFT_RANGE_XY = (LIFT_RANGE[0], LIFT_RANGE[3], LIFT_RANGE[1], LIFT_RANGE[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="e2e_wm", choices=["e2e_wm", "e2e_base"])
    ap.add_argument("--law-cfg", default="projects/configs/law/default.py")
    ap.add_argument("--law-ckpt", default="ckpts/LAW.pth")
    ap.add_argument("--wm-ckpt", default="work_dirs/agentwm/stage5/s5c_gtraster/ckpt.pth",
                    help="warm-start the world model (its input channels differ, so only "
                         "the trajectory/memory/decoder weights transfer)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--backbone-lr-scale", type=float, default=0.1)
    ap.add_argument("--lam-wm", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=-1)
    ap.add_argument("--limit-val", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", -1)),
                    help="set by torch.distributed.launch; -1 = single process")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    ddp = args.local_rank >= 0
    if ddp:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl")
        rank = torch.distributed.get_rank()
        world = torch.distributed.get_world_size()
        dev = f"cuda:{args.local_rank}"
    else:
        rank, world, dev = 0, 1, args.device
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    use_wm = args.arm == "e2e_wm"
    cfg = WINDOWS["fwd"]()

    tr = E2EImageDataset("data/agent_world_oracle/v2_train.pkl",
                         "data/nuscenes/vad_nuscenes_infos_temporal_train.pkl", cfg,
                         args.limit_train, "work_dirs/agentwm/v6/motion/pred_train.npz")
    va = E2EImageDataset("data/agent_world_oracle/v2_val.pkl",
                         "data/nuscenes/vad_nuscenes_infos_temporal_val.pkl", cfg,
                         args.limit_val, "work_dirs/agentwm/v6/motion/pred_val_full.npz")
    samp = torch.utils.data.distributed.DistributedSampler(tr) if ddp else None
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=samp is None, sampler=samp,
                       num_workers=args.workers, collate_fn=collate_img,
                       pin_memory=True, drop_last=True)
    # evaluation runs on rank 0 only: the ST-P3 metric is CPU-bound bookkeeping and
    # gathering it across ranks would add a failure mode for no speed-up
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate_img, pin_memory=True)

    model = ImageE2E(args.law_cfg, args.law_ckpt, cfg, use_wm=use_wm).to(dev)
    core = model
    if use_wm and args.wm_ckpt and os.path.exists(args.wm_ckpt):
        sd = torch.load(args.wm_ckpt, map_location="cpu")["model"]
        own = model.wm.state_dict()
        ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.wm.load_state_dict(ok, strict=False)
        print(f"warm-started {len(ok)}/{len(own)} world-model tensors", flush=True)

    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank], output_device=args.local_rank,
            find_unused_parameters=True)
    bb = list(core.backbone.parameters())
    rest = [p for n, p in core.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": rest, "lr": args.lr},
         {"params": bb, "lr": args.lr * args.backbone_lr_scale}],
        weight_decay=0.01, betas=(0.9, 0.95))
    steps = args.epochs * max(len(dl_tr), 1)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.cuda.amp.GradScaler()
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(dev)
    if rank == 0:
        print(f"arm={args.arm} params: backbone {sum(p.numel() for p in bb)/1e6:.1f}M "
              f"+ rest {sum(p.numel() for p in rest)/1e6:.1f}M | train={len(tr)} "
              f"val={len(va)} | world={world}", flush=True)

    for ep in range(1, args.epochs + 1):
        if samp is not None:
            samp.set_epoch(ep)
        model.train(); tot, nb, t0 = {}, 0, time.time()
        for b in dl_tr:
            b.pop("_meta", None)
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            with torch.cuda.amp.autocast():
                pred, out, bb_ = model(b)
                tgt, m = b["plan_tgt"][:, 0], b["plan_tgt_mask"][:, 0][..., None]
                loss = (F.smooth_l1_loss(pred, tgt, beta=0.5, reduction="none")
                        * m).sum() / m.sum().clamp_min(1)
                logs = {"plan": float(loss)}
                if use_wm:
                    wl, _ = compute_losses(core.wm, out, bb_, cfg, tc)
                    loss = loss + args.lam_wm * wl
                    logs["wm"] = float(wl)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in logs.items():
                tot[k] = tot.get(k, 0.0) + v
            nb += 1
        if rank != 0:
            continue
        print(f"ep {ep:3d}/{args.epochs} lr {sched.get_last_lr()[0]:.2e} "
              + " ".join(f"{k} {v/max(nb,1):.4f}" for k, v in sorted(tot.items()))
              + f" | {time.time()-t0:.0f}s", flush=True)
        torch.save({"model": core.state_dict(), "args": vars(args)},
                   os.path.join(args.out, "ckpt.pth"))

    # ---------------- evaluation on the nuScenes ST-P3 metric ----------------
    if ddp:
        torch.distributed.barrier()
        if rank != 0:
            return
    model = core
    model.eval(); pm = PlanningMetric(); acc, n_valid, ious = {}, 0, []
    with torch.no_grad():
        for b in dl_va:
            meta = b.pop("_meta")
            bd = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            pred, out, bb_ = model(bd)
            lid = actor_to_lidar(pred[:, :N_PLAN].float(), bd["b_actor"],
                                 bd["to_lidar"]).cpu()
            if out is not None:
                for h in cfg.horizons:
                    lg = _decode(core.wm, core.wm.occ_dec, out, bb_, h, cfg, tc)[0][:, 0]
                    ious.append(float(_iou(lg.sigmoid(),
                                           bb_[f"occ_tgt_{h}"].flatten(0, 1)).mean()))
            for s in range(lid.shape[0]):
                if b["fut_valid"][s] < 0.5:
                    continue
                n_valid += 1
                seg, ped = pm.get_label(_Boxes(torch.from_numpy(meta[s]["boxes9"])),
                                        torch.from_numpy(meta[s]["feats"])[None])
                occ = torch.logical_or(seg, ped)
                for k, v in stp3_metrics(pm, lid[s], b["gt_plan"][s].cumsum(0), occ).items():
                    acc[k] = acc.get(k, 0.0) + v
    res = {k: v / max(n_valid, 1) for k, v in acc.items()}
    res["wm_iou"] = float(np.mean(ious)) if ious else -1.0
    res["n_valid"] = n_valid
    json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    l2 = [res[f"L2_{i}s"] for i in (1, 2, 3)]
    col = [100 * res[f"box_col_{i}s"] for i in (1, 2, 3)]
    print(f"[{args.arm}] L2 {l2[0]:.3f}/{l2[1]:.3f}/{l2[2]:.3f} (avg {np.mean(l2):.3f})  "
          f"col {col[0]:.3f}/{col[1]:.3f}/{col[2]:.3f} (avg {np.mean(col):.3f})  "
          f"wm_iou {res['wm_iou']:.4f}  n={n_valid}", flush=True)


if __name__ == "__main__":
    main()
