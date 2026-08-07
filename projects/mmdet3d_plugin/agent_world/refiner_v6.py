"""Stage 4 on the oracle: future-aware ego planning refiner (design Sec. 11, Q5).

Refines the ego's initial predicted plan using imagined futures, exactly the
design's pipeline: pool each actor's predicted future world latents f_{i,h}
(11.2), cross-attend from the ego query, and predict a residual Delta-tau (11.3).
Everything downstream of the frozen Stage-2/3 modules; only the refiner trains.

The arms answer design Q5 ("does the world model improve planning beyond motion
prediction?", success criterion 29.4) with the audit's capacity-matched control:

    init      the motion predictor's ego plan, untouched (Stage-3 output)
    traj      refiner conditioned on neighbours' PREDICTED trajectories only
              -- the "agent trajectory feature to planner" control (risk 8)
    wm        refiner additionally sees the frozen WM's future latents under
              predicted conditioning (deployment-realistic)          <- the claim
    traj_gt   refiner with GT neighbour trajectories -- isolates how much of the
              remaining gap is motion-prediction error rather than refiner limits

`traj` and `wm` share one architecture; `traj` zeroes the WM memory tokens, so
the comparison is content-matched, not capacity-matched-by-accident.

Run (after Stage 3 produced motion predictions and wm_sched)::

    python projects/mmdet3d_plugin/agent_world/refiner_v6.py \
        --wm-ckpt work_dirs/agentwm/v6/wm_sched/ckpt.pth \
        --pred-train work_dirs/agentwm/v6/motion/pred_train.npz \
        --pred-val work_dirs/agentwm/v6/motion/pred_val.npz \
        --arm wm --out work_dirs/agentwm/v6/refiner_wm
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agent_world.oracle_dataset_v2 import SceneCfg
from agent_world.openloop_v6 import gt_future_occ, EGO_L, EGO_W, MARGIN
from agent_world.rasterizer_v2 import _fill_boxes
from agent_world.train_v6 import SceneDataset, WMSystem, collate
from agent_world.world_model_v3 import TrajEncoder, _Block, metric_pe

CLASSES = ["vehicle", "pedestrian", "cyclist"]


class EgoRefinerV6(nn.Module):
    """CrossAttn(q_ego, {f_{i,h}} u {E_tau(tau_j^(0))}) -> Delta-tau (design 11.2-11.3)."""

    def __init__(self, hidden=192, n_heads=6, n_layers=2, traj_len=8,
                 n_horizons=3, num_classes=3, use_wm=True):
        super().__init__()
        self.hidden = hidden
        self.use_wm = use_wm
        self.traj_enc = TrajEncoder(traj_len, hidden)
        self.wm_proj = nn.Linear(hidden, hidden)
        self.horizon_emb = nn.Embedding(n_horizons, hidden)
        self.kind_emb = nn.Embedding(2, hidden)              # 0 = traj token, 1 = wm token
        self.class_emb = nn.Embedding(num_classes, hidden)
        # nuScenes planners are given the route command (left/right/straight);
        # without it ego ADE saturates because the model cannot know which way the
        # route turns. Optional so the Stage-4 refiner arms are unchanged.
        self.cmd_emb = nn.Embedding(3, hidden)
        self.pe_proj = nn.Linear(hidden, hidden)
        self.mem_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList([_Block(hidden, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, traj_len * 2))
        nn.init.normal_(self.head[-1].weight, std=1e-3)      # start at Delta-tau ~ 0
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, init_traj, nbr_traj, nbr_pos, nbr_cls, wm_feats, actor_mask,
                cmd=None):
        """init_traj (B,T,2); nbr_traj (B,A,T,2) tau_j^(0); nbr_pos (B,A,2);
        wm_feats (B,A,Hh,H) pooled f_{i,h}; actor_mask (B,A). All in the ego frame."""
        b, a = nbr_pos.shape[:2]
        q = self.traj_enc(init_traj)[:, None, :]                              # (B,1,H)
        pe = self.pe_proj(metric_pe(nbr_pos, self.hidden))
        m_traj = (self.traj_enc(nbr_traj) + pe + self.class_emb(nbr_cls)
                  + self.kind_emb.weight[0])                                  # (B,A,H)
        toks = [m_traj]
        if self.use_wm:
            m_wm = (self.wm_proj(wm_feats) + pe[:, :, None]
                    + self.class_emb(nbr_cls)[:, :, None]
                    + self.horizon_emb.weight[None, None]
                    + self.kind_emb.weight[1])                                # (B,A,Hh,H)
            toks.append(m_wm.flatten(1, 2))
        mem = self.mem_norm(torch.cat(toks, dim=1))                           # (B,M,H)
        # Memory is laid out BLOCKWISE -- [A traj tokens][A*Hh wm tokens] -- so the
        # padding mask must be built the same way. The old repeat_interleave built
        # an actor-INTERLEAVED mask, which in the wm arms attended padding actors'
        # trajectory tokens while masking real actors' wm tokens.
        am = actor_mask.bool()
        kpm = ~torch.cat([am, am.repeat_interleave(wm_feats.shape[2], dim=1)], 1) \
            if self.use_wm else ~am
        kpm[kpm.all(dim=1), 0] = False
        cond = self.traj_enc(init_traj)
        if cmd is not None:
            e = self.cmd_emb(cmd)
            q = q + e[:, None, :]
            cond = cond + e
        x = q
        for blk in self.blocks:
            x = blk(x, mem, cond, key_padding_mask=kpm)
        delta = self.head(self.out_norm(x[:, 0])).reshape(b, -1, 2)
        return init_traj + delta                                              # residual (11.3)


@torch.no_grad()
def wm_future_feats(wm_sys, b, cfg):
    """Frozen WM under PREDICTED conditioning -> pooled f_{i,h} (B, A, Hh, H) (design 11.2)."""
    bb = dict(b)
    bb["neighbor_traj"], bb["neighbor_traj_mask"] = b["pred_neighbor_traj"], b["pred_neighbor_traj_mask"]
    bb["self_traj"] = b["pred_self_traj"]
    bb["self_traj_mask"] = torch.ones_like(b["self_traj_mask"])
    out = wm_sys(bb)
    B, A = b["class_ids"].shape
    return torch.stack([out[h].mean(dim=1).reshape(B, A, -1) for h in cfg.horizons], dim=2)


def collision_rate(scenes_all, idxs, trajs, cfg, device):
    """Fraction of scenes whose ego trajectory footprint hits the GT future scene."""
    from agent_world.oracle_dataset_v2 import _cell_centres
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float()
    fp = ((tc[..., 0].abs() <= EGO_L / 2 + MARGIN) &
          (tc[..., 1].abs() <= EGO_W / 2 + MARGIN)).float().numpy()
    h_idx = {h: i - 1 for i, h in enumerate(cfg.traj_offsets, 1)}
    hits = []
    for s_i, tr in zip(idxs, trajs):
        scene = scenes_all[s_i]
        hit = 0.0
        for h in cfg.horizons:
            p = tr[h_idx[h]]
            step_prev = tr[h_idx[h] - 1] if h_idx[h] > 0 else np.zeros(2)
            yaw = math.atan2(*(p - step_prev)[::-1]) if np.linalg.norm(p - step_prev) > 0.1 else 0.0
            g_all, _ = gt_future_occ(scene, (p[0], p[1], yaw), h, cfg)
            if float((g_all * fp).sum()) > 1.0:
                hit = 1.0
                break
        hits.append(hit)
    return float(np.mean(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--pred-train", required=True)
    ap.add_argument("--pred-val", required=True)
    ap.add_argument("--wm-ckpt", default=None)
    ap.add_argument("--arm", required=True, choices=["traj", "wm", "traj_gt"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=900)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    cfg = SceneCfg()
    tr = SceneDataset(args.train, cfg, pred_path=args.pred_train, traj_source="sched")
    va = SceneDataset(args.val, cfg, args.limit_val, pred_path=args.pred_val, traj_source="sched")
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=True)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, persistent_workers=True)

    wm_sys = None
    if args.arm == "wm":
        ck = torch.load(args.wm_ckpt, map_location="cpu")
        a = ck["args"]
        wm_sys = WMSystem(SceneCfg(rel_velocity=a.get("rel_velocity", False)),
                          a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                          use_class_adapter=not a["no_class_adapter"],
                          use_neighbor_traj=not a["no_neighbor_traj"],
                          use_self_traj=not a["no_self_traj"],
                          use_occ_dec=not a["no_occ_dec"]).to(device).eval()
        wm_sys.load_state_dict(ck["model"])
        for p in wm_sys.parameters():
            p.requires_grad_(False)

    ref = EgoRefinerV6(traj_len=len(cfg.traj_offsets), n_horizons=len(cfg.horizons),
                       use_wm=args.arm == "wm").to(device)
    print(f"arm={args.arm} refiner params={sum(p.numel() for p in ref.parameters())/1e6:.2f}M "
          f"train={len(tr)} val={len(va)}", flush=True)
    opt = torch.optim.AdamW(ref.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(dl_tr)
    warm = max(int(0.05 * steps), 50)
    lrs = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm
        else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(steps - warm, 1))))

    def batch_io(b):
        """Refiner inputs from a 'sched' batch. Ego = actor 0; all in the ego frame."""
        init = b["pred_self_traj"][:, 0]
        nbr = b["pred_neighbor_traj"][:, 0] if args.arm != "traj_gt" else b["neighbor_traj"][:, 0]
        wmf = None
        if wm_sys is not None:
            wmf = wm_future_feats(wm_sys, b, cfg).detach()
        else:
            B, A = b["class_ids"].shape
            wmf = torch.zeros(B, A, len(cfg.horizons), ref.hidden, device=init.device)
        return init, nbr, b["neighbor_pos"][:, 0], b["class_ids"], wmf

    t0 = time.time()
    for ep in range(args.epochs):
        ref.train()
        tot, nb = 0.0, 0
        for b in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            init, nbr, npos, ncls, wmf = batch_io(b)
            out = ref(init, nbr, npos, ncls, wmf, b["actor_mask"])
            m = b["self_traj_mask"][:, 0]
            loss = (F.smooth_l1_loss(out, b["self_traj"][:, 0], beta=0.5,
                                     reduction="none").sum(-1) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
            opt.step(); lrs.step()
            tot += float(loss.detach()); nb += 1
        print(f"ep {ep+1:>3}/{args.epochs} loss {tot/max(nb,1):.4f} | {time.time()-t0:.0f}s",
              flush=True)

    # ---- evaluation: L2 at the WM horizons + collision of the refined plan ----
    ref.eval()
    h_steps = [h - 1 for h in cfg.horizons]                       # traj indices of 1/2/4 s
    res = {k: [] for k in ["l2_init", "l2_ref"]}
    all_idx, init_np, ref_np = [], [], []
    with torch.no_grad():
        for b in dl_va:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            init, nbr, npos, ncls, wmf = batch_io(b)
            out = ref(init, nbr, npos, ncls, wmf, b["actor_mask"])
            gt = b["self_traj"][:, 0]
            m = b["self_traj_mask"][:, 0]
            for s in range(gt.shape[0]):
                steps_ok = [t for t in h_steps if m[s, t] > 0.5]
                if not steps_ok:
                    continue
                res["l2_init"].append(float((init[s, steps_ok] - gt[s, steps_ok]).norm(dim=-1).mean()))
                res["l2_ref"].append(float((out[s, steps_ok] - gt[s, steps_ok]).norm(dim=-1).mean()))
                all_idx.append(int(b["idx"][s]))
                init_np.append(init[s].cpu().numpy()); ref_np.append(out[s].cpu().numpy())

    col_init = collision_rate(va.scenes, all_idx, init_np, cfg, device)
    col_ref = collision_rate(va.scenes, all_idx, ref_np, cfg, device)
    summary = dict(arm=args.arm, n=len(all_idx),
                   l2_init=float(np.mean(res["l2_init"])), l2_ref=float(np.mean(res["l2_ref"])),
                   col_init=col_init, col_ref=col_ref)
    print(json.dumps(summary, indent=2), flush=True)
    json.dump(summary, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    np.savez(os.path.join(args.out, "rows.npz"),
             idx=np.array(all_idx), l2_init=np.array(res["l2_init"]),
             l2_ref=np.array(res["l2_ref"]))
    torch.save({"model": ref.state_dict(), "args": vars(args)},
               os.path.join(args.out, "ckpt.pth"))


if __name__ == "__main__":
    main()
