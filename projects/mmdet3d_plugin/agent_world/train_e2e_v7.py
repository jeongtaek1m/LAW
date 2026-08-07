"""Stage-5 E2E: train the world model and the planner JOINTLY (design Sec. 13).

Everything before this trained the WM alone and then used it, frozen, to score or
refine plans. That setup answered "is the imagined future useful?" and the answer
was: useful as an occupancy cost, but its trajectory conditioning does not help
candidate ranking (GATE_29_4_REPORT.md). The remaining untested claim is that the
gap closes once the world model is trained THROUGH the planning loss.

What is and is not end-to-end here. The released VAD checkpoints perceive at
chance on this server (STATUS.md, "Stage-5c corrections" item 5), so an image-to-
plan run would be measuring a broken backbone. Perception is therefore held at GT
rasters and everything downstream of it -- the shared agent-centric transition,
its decoders, and the planner head -- is trained jointly. The comparison that
carries the claim is between arms that differ ONLY in whether the planner sees
the world model, so holding perception fixed costs the argument nothing.

Arms::

    traj        planner sees neighbours' PREDICTED trajectories only (the control
                the design calls "trajectory-only")
    wm_frozen   + the frozen WM's pooled future latents (= Stage 4, known null)
    wm_joint    + the WM, trained jointly through the planning loss   <- the claim
    wm_joint_aux  wm_joint, but the WM keeps its own prediction loss as an
                auxiliary -- the control for "did joint training just turn the WM
                into extra planner capacity?"

Reported per arm: planning ADE in the actor frame, the nuScenes ST-P3 metric
(L2 / collision) after converting to the LIDAR frame, and the WM's own future
occupancy IoU. That last one is the point of the aux arm: if planning improves
while IoU collapses, the module stopped being a world model.

Run::

    bash projects/mmdet3d_plugin/agent_world/run_e2e_v7.sh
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agent_world.oracle_dataset_v2 import EGO_BOX_DX, SceneCfg, _cell_centres
from agent_world.plan_s5 import (PC_BEV, PlanningMetric, STP3_DX, STP3_H, STP3_W,
                                 VAD_CLASSES, _Boxes, _rot, stp3_metrics)
from agent_world.refiner_v6 import EgoRefinerV6
from agent_world.stage5_data import WINDOWS, quaternion_yaw
from agent_world.train_v6 import (SceneDataset, WMSystem, _decode, _iou, collate,
                                  compute_losses)
from agent_world.world_model_v3 import warp_occupancy

N_PLAN = 6                       # the benchmark scores 3 s = 6 keyframes


class E2EDataset(SceneDataset):
    """Oracle scenes + the pkl fields the ST-P3 metric needs, joined on the token."""

    def __init__(self, oracle_pkl, vad_pkl, cfg, limit=-1, pred_path=None):
        # 'sched' (NOT 'pred'): the 'pred' branch OVERWRITES self_traj with the
        # motion predictor's forecast, which would make the planner imitate a 1.1 m
        # surrogate of the ego future instead of the ego future. 'sched' keeps GT in
        # self_traj and exposes the forecasts under pred_* keys, so the target stays
        # ground truth while every INPUT stays deployment-honest.
        super().__init__(oracle_pkl, cfg, limit, pred_path=pred_path,
                         traj_source="sched" if pred_path else "gt")
        infos = pickle.load(open(vad_pkl, "rb"))["infos"]
        self.by_tok = {i["token"]: i for i in infos}
        # keep only keyframes the pkl knows about AND (if conditioning on predicted
        # trajectories) the ones the prediction cache covers; preds are keyed by the
        # ORIGINAL dataset index, so they must be renumbered alongside the filter.
        keep = [k for k, s in enumerate(self.scenes) if s["token"] in self.by_tok
                and (self.preds is None or k in self.preds)]
        self.scenes = [self.scenes[k] for k in keep]
        self.scene_ids = [self.scene_ids[k] for k in keep]
        if self.preds is not None:
            self.preds = {n: self.preds[k] for n, k in enumerate(keep)}

    def __getitem__(self, i):
        out = super().__getitem__(i)
        # The planning TARGET is the GT ego future; the planner's INPUTS are the
        # predicted trajectories. Keeping them distinct also removes a shortcut:
        # neighbor_traj[0, 0] is the ego's own row, so with GT on both sides the
        # target was bit-identical to an input memory token and could be copied.
        out["plan_tgt"], out["plan_tgt_mask"] = out["self_traj"], out["self_traj_mask"]
        if "pred_self_traj" in out:
            out["self_traj"] = out.pop("pred_self_traj")
            out["self_traj_mask"] = torch.ones_like(out["plan_tgt_mask"])
            out["neighbor_traj"] = out.pop("pred_neighbor_traj")
            out["neighbor_traj_mask"] = out.pop("pred_neighbor_traj_mask")
        info = self.by_tok[self.scenes[i]["token"]]
        # ---- geometry to hand the plan to the ST-P3 metric ----
        # The oracle's ego actor frame is x-forward about the BOX CENTRE; the
        # metric scores the LIDAR ORIGIN's path in the LIDAR frame, where forward
        # is +y. b = box centre relative to the lidar origin, in the actor frame.
        l2e_t = np.asarray(info["lidar2ego_translation"], np.float64)
        l2e_yaw = quaternion_yaw(info["lidar2ego_rotation"])
        o_yaw = -l2e_yaw
        o_xy = -(l2e_t[:2] @ _rot(-l2e_yaw).T)
        p0 = np.array([o_xy[0] + EGO_BOX_DX * np.cos(o_yaw),
                       o_xy[1] + EGO_BOX_DX * np.sin(o_yaw), o_yaw])
        out["b_actor"] = torch.tensor(p0[:2] @ _rot(-p0[2]).T, dtype=torch.float32)
        out["to_lidar"] = torch.tensor(_rot(o_yaw).T, dtype=torch.float32)
        out["gt_plan"] = torch.tensor(np.asarray(info["gt_ego_fut_trajs"], np.float32))
        out["fut_valid"] = torch.tensor(float(bool(info["fut_valid_flag"])))
        out["cmd"] = torch.tensor(int(np.argmax(info["gt_ego_fut_cmd"])))

        gb = info["gt_boxes"]
        gm = (np.asarray(info["valid_flag"], bool)
              & np.array([n in VAD_CLASSES for n in info["gt_names"]], bool)
              & (gb[:, 0] > PC_BEV[0]) & (gb[:, 0] < PC_BEV[2])
              & (gb[:, 1] > PC_BEV[1]) & (gb[:, 1] < PC_BEV[3]))
        out["_meta"] = dict(
            boxes9=np.c_[gb[gm], np.nan_to_num(info["gt_velocity"][gm])].astype(np.float32),
            feats=np.concatenate([info["gt_agent_fut_trajs"][gm],
                                  info["gt_agent_fut_masks"][gm],
                                  info["gt_agent_fut_goal"][gm][..., None],
                                  info["gt_agent_lcf_feat"][gm],
                                  info["gt_agent_fut_yaw"][gm]], -1).astype(np.float32))
        return out


# per-SCENE tensors: train_v6's collate pads everything along the actor axis, so
# these have to be stacked separately or a (2,) lever arm becomes 9 lever arms.
SCENE_LEVEL = ("b_actor", "to_lidar", "gt_plan", "fut_valid", "cmd")


def collate_e2e(batch):
    meta = [b.pop("_meta") for b in batch]
    scene = {k: torch.stack([b.pop(k) for b in batch]) for k in SCENE_LEVEL}
    out = collate(batch)
    out.update(scene)
    out["_meta"] = meta
    return out


def actor_to_lidar(traj, b_actor, to_lidar):
    """(B,T,2) ego BOX-CENTRE displacements in the actor frame -> LIDAR-frame plan.

    The plan the metric scores tracks the LIDAR ORIGIN. A rigid body puts the box
    centre at ref + R(dpsi) b, so the reference path is the box-centre path minus
    the lever-arm term (R(dpsi) - I) b. dpsi is read off the path's own heading.
    """
    d = torch.diff(torch.cat([torch.zeros_like(traj[:, :1]), traj], 1), dim=1)
    yaw = torch.atan2(d[..., 1], d[..., 0])
    moving = d.norm(dim=-1) > 0.15
    prev = torch.zeros_like(yaw[:, 0])
    cols = []
    for t in range(traj.shape[1]):                       # hold heading when crawling
        prev = torch.where(moving[:, t], yaw[:, t], prev)
        cols.append(prev)
    dpsi = torch.stack(cols, 1)
    c, s = torch.cos(dpsi), torch.sin(dpsi)
    bx, by = b_actor[:, None, 0], b_actor[:, None, 1]
    ref = torch.stack([traj[..., 0] - ((c - 1) * bx - s * by),
                       traj[..., 1] - (s * bx + (c - 1) * by)], -1)
    return torch.einsum("bij,btj->bti", to_lidar.transpose(1, 2), ref)


class Planner(nn.Module):
    """Ego plan head. ``use_wm`` switches the world-model memory on."""

    def __init__(self, cfg, hidden=192, use_wm=True):
        super().__init__()
        self.use_wm = use_wm
        self.net = EgoRefinerV6(hidden=hidden, traj_len=len(cfg.traj_offsets),
                                n_horizons=len(cfg.horizons), use_wm=use_wm)

    def forward(self, init_traj, b, wm_feats):
        return self.net(init_traj, b["neighbor_traj"][:, 0], b["neighbor_pos"][:, 0],
                        b["class_ids"], wm_feats, b["actor_mask"], cmd=b["cmd"])


def pooled_wm(out, cfg, b):
    """(B,A,Hh,H) pooled future latents f_{i,h} for every actor."""
    B, A = b["class_ids"].shape
    return torch.stack([out[h].mean(1).reshape(B, A, -1) for h in cfg.horizons], dim=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["traj", "wm_frozen", "wm_shuffle", "wm_joint",
                             "wm_joint_aux"])
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--vad-pkl-train", default="data/nuscenes/vad_nuscenes_infos_temporal_train.pkl")
    ap.add_argument("--vad-pkl-val", default="data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
    ap.add_argument("--pred-train", default="work_dirs/agentwm/v6/motion/pred_train.npz")
    ap.add_argument("--pred-val", default="work_dirs/agentwm/v6/motion/pred_val_full.npz")
    ap.add_argument("--wm-ckpt", default="work_dirs/agentwm/stage5/s5c_gtraster/ckpt.pth")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wm-lr-scale", type=float, default=0.1,
                    help="the fine-tuned WM gets a smaller LR than the fresh head")
    ap.add_argument("--lam-wm", type=float, default=1.0,
                    help="weight of the WM's own prediction loss (aux arm)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit-val", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    os.makedirs(args.out, exist_ok=True)
    use_wm = args.arm != "traj"
    joint = args.arm in ("wm_joint", "wm_joint_aux")
    # wm_shuffle answers "is the wm arm's gain content or just capacity?": identical
    # token count and identical trainable parameters, but the latents come from a
    # DIFFERENT scene, so nothing about this scene's future is in them.
    shuffle = args.arm == "wm_shuffle"

    ck = torch.load(args.wm_ckpt, map_location="cpu")
    a = ck["args"]
    cfg = WINDOWS[a.get("window", "fwd")](rel_velocity=a.get("rel_velocity", False))
    tr = E2EDataset(args.train, args.vad_pkl_train, cfg, -1, args.pred_train)
    va = E2EDataset(args.val, args.vad_pkl_val, cfg, args.limit_val, args.pred_val)
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate_e2e, pin_memory=True, drop_last=True)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate_e2e, pin_memory=True)

    wm = WMSystem(cfg, a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                  use_class_adapter=not a["no_class_adapter"],
                  use_neighbor_traj=not a["no_neighbor_traj"],
                  use_self_traj=not a["no_self_traj"],
                  use_occ_dec=not a["no_occ_dec"], frame=a.get("frame", "agent"),
                  separate=a.get("separate", "none")).to(device)
    wm.load_state_dict(ck["model"])
    if not joint:
        wm.eval()
        for p in wm.parameters():
            p.requires_grad_(False)
    planner = Planner(cfg, a["hidden"], use_wm=use_wm).to(device)

    groups = [{"params": planner.parameters(), "lr": args.lr}]
    if joint:
        groups.append({"params": wm.parameters(), "lr": args.lr * args.wm_lr_scale})
    opt = torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.95))
    steps = args.epochs * max(len(dl_tr), 1)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.cuda.amp.GradScaler()
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
    n_par = sum(p.numel() for p in planner.parameters())
    print(f"arm={args.arm} planner={n_par/1e6:.2f}M joint={joint} "
          f"train={len(tr)} val={len(va)}", flush=True)

    def run_wm(b):
        out = wm(b)
        f = pooled_wm(out, cfg, b)
        return out, (f.roll(1, dims=0) if shuffle else f)

    def plan_of(b):
        """Initial plan to refine: the Stage-3 motion predictor's ego forecast
        (self_traj now holds the PREDICTION, see E2EDataset). Falls back to a
        constant-velocity extrapolation from the ego's own history."""
        if args.pred_train:
            return b["self_traj"][:, 0]
        v = b["hist_traj"][:, 0, -1]                       # position 0.5 s ago
        step = -v                                          # forward displacement per 0.5 s
        t = torch.arange(1, len(cfg.traj_offsets) + 1, device=v.device, dtype=v.dtype)
        return step[:, None, :] * t[None, :, None]

    for ep in range(1, args.epochs + 1):
        planner.train()
        if joint:
            wm.train()
        tot, nb, t0 = {}, 0, time.time()
        for b in dl_tr:
            b.pop("_meta", None)
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            with torch.cuda.amp.autocast():
                if use_wm:
                    if joint:
                        out, feats = run_wm(b)
                    else:
                        with torch.no_grad():
                            out, feats = run_wm(b)
                        feats = feats.detach()
                else:
                    out, feats = None, torch.zeros(
                        *b["class_ids"].shape, len(cfg.horizons), a["hidden"],
                        device=device)
                pred = planner(plan_of(b), b, feats.float())
                tgt = b["plan_tgt"][:, 0]
                m = b["plan_tgt_mask"][:, 0][..., None]
                loss = (F.smooth_l1_loss(pred, tgt, beta=0.5, reduction="none")
                        * m).sum() / m.sum().clamp_min(1)
                logs = {"plan": float(loss)}
                if args.arm == "wm_joint_aux":
                    wl, wlogs = compute_losses(wm, out, b, cfg, tc)
                    loss = loss + args.lam_wm * wl
                    logs["wm"] = float(wl)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                [p for g in groups for p in g["params"]], 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in logs.items():
                tot[k] = tot.get(k, 0.0) + v
            nb += 1
        msg = " ".join(f"{k} {v/max(nb,1):.4f}" for k, v in sorted(tot.items()))
        print(f"ep {ep:3d}/{args.epochs} lr {sched.get_last_lr()[0]:.2e} {msg} "
              f"| {time.time()-t0:.0f}s", flush=True)

    torch.save({"planner": planner.state_dict(), "wm": wm.state_dict(),
                "args": vars(args)}, os.path.join(args.out, "ckpt.pth"))

    # ---------------- evaluation ----------------
    planner.eval()
    wm.eval()
    pm = PlanningMetric()
    acc, n_valid, ious = {}, 0, []
    with torch.no_grad():
        for b in dl_va:
            meta = b.pop("_meta")
            bd = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                  for k, v in b.items()}
            if use_wm:
                out, feats = run_wm(bd)
            else:
                out, feats = None, torch.zeros(
                    *bd["class_ids"].shape, len(cfg.horizons), a["hidden"], device=device)
            pred = planner(plan_of(bd), bd, feats.float())
            lidar = actor_to_lidar(pred[:, :N_PLAN].float(), bd["b_actor"],
                                   bd["to_lidar"]).cpu()
            if out is not None:                    # does the WM still model the world?
                for h in cfg.horizons:
                    lg = _decode(wm, wm.occ_dec, out, bd, h, cfg, tc)[0][:, 0]
                    ious.append(float(_iou(lg.sigmoid(),
                                           bd[f"occ_tgt_{h}"].flatten(0, 1)).mean()))
            for s in range(lidar.shape[0]):
                if b["fut_valid"][s] < 0.5:
                    continue
                n_valid += 1
                seg, ped = pm.get_label(_Boxes(torch.from_numpy(meta[s]["boxes9"])),
                                        torch.from_numpy(meta[s]["feats"])[None])
                occ = torch.logical_or(seg, ped)
                gt = b["gt_plan"][s].cumsum(0)
                for k, v in stp3_metrics(pm, lidar[s], gt, occ).items():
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
