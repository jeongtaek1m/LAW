"""Train + evaluate the shared agent-centric BEV world model on the GT-raster oracle.

Experimental contract (design Sec. 19, 29):

* Baselines are *nested*, so every gain is attributable to one thing:
    ``static-copy``    -- the design's Sec. 19.4 baseline: current occupancy, no motion at all.
    ``analytic-warp``  -- current occupancy warped by the focal's OWN measured ego-motion.
                          Removes the ego-motion confound that made the earlier
                          "correct << shuffled" result meaningless.
    ``model``          -- analytic warp plus the predicted residual flow. The ONLY
                          extra information is the joint trajectories, because the
                          input is a single time step: a neighbour's velocity is
                          not observable from one frame.
    ``GT-flow``        -- the analytic ceiling of this parameterisation.
* Diagnostics are computed on the SAME samples with DETERMINISTIC permutations, so
  every arm/seed sees literally the same perturbation (design 19.1-19.2):
    ``nbr-shuffled(id)``    tau_j <- tau_{pi(j)} verbatim.
    ``nbr-shuffled(disp)``  agent j keeps its own position but gets pi(j)'s
                            displacement -- a strictly harder test, since the
                            model cannot reject the condition as geometrically
                            impossible.
    ``nbr-removed``         neighbour trajectories zeroed, self kept.
  Only NEIGHBOUR conditions are perturbed; the focal's own trajectory stays
  correct, so a degradation cannot be attributed to losing self-motion.
* Health gates run before and after training (a dead decoder silently produced
  the previous null result): activation liveness + a hard sensitivity check that
  the output actually moves when the conditioning moves.

Run::

    python projects/mmdet3d_plugin/agent_world/train_v6.py \
        --train data/agent_world_oracle/v2_train.pkl \
        --val   data/agent_world_oracle/v2_val.pkl \
        --epochs 20 --out work_dirs/agentwm/v6_full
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
from torch.utils.data import DataLoader, Dataset

from agent_world.oracle_dataset_v2 import SceneCfg, _cell_centres, build_scene_tensors_v2
from agent_world.rasterizer_v2 import N_CHANNELS, N_CLASSES
from agent_world.world_model_v3 import (
    AgentCentricWorldModelV3, FlowDecoder, OccDecoder, activation_health, analytic_source,
    sample_field, warp_occupancy,
)

EVAL_PERM_SEED = 20260801
CLASS_NAMES = ["vehicle", "pedestrian", "cyclist"]


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
class SceneDataset(Dataset):
    def __init__(self, path, cfg: SceneCfg, limit: int = -1,
                 pred_path: str = None, traj_source: str = "gt"):
        """``traj_source``: 'gt' | 'pred' | 'sched' (design Stage 3).

        'pred'  -- REPLACE the conditioning trajectories with the motion
                   predictor's outputs (masks all-valid: a deployed system does
                   not know an agent will vanish). Targets are untouched.
        'sched' -- keep BOTH; the training loop mixes per actor with prob p.
        """
        blob = pickle.load(open(path, "rb"))
        self.scenes = blob["scenes"][:limit] if limit > 0 else blob["scenes"]
        self.map_store = blob["map_store"]
        self.cfg = cfg
        self.traj_source = traj_source
        self.preds = None
        if traj_source != "gt":
            assert pred_path, f"traj_source={traj_source} needs --pred-*"
            z = np.load(pred_path)
            self.preds = {int(k): z[k] for k in z.files}
        # nuScenes scene id per keyframe: the bootstrap must resample DRIVING SCENES,
        # not keyframes -- consecutive keyframes of one 20 s scene are near-duplicates,
        # so clustering on the keyframe index understates every CI by a large factor.
        vocab = {}
        self.scene_ids = []
        for s in self.scenes:
            vocab.setdefault(s["scene_token"], len(vocab))
            self.scene_ids.append(vocab[s["scene_token"]])
        self.n_scene = len(vocab)

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        d = build_scene_tensors_v2(self.scenes[i], self.map_store, self.cfg)
        cfg = self.cfg
        out = dict(
            idx=i, sid=self.scene_ids[i],
            U_t=d["U_t"].half(), occ_src=d["occ_src"].half(),
            self_traj=d["self_traj"], self_traj_mask=d["self_traj_mask"],
            neighbor_traj=d["neighbor_traj"], neighbor_traj_mask=d["neighbor_traj_mask"],
            neighbor_pos=d["neighbor_pos"], relation_feats=d["relation_feats"],
            class_ids=d["class_ids"], role_ids=d["role_ids"],
            hist_traj=d["hist_traj"], hist_mask=d["hist_mask"],
            states=d["states"], size_lw=d["size_lw"],
        )
        if self.preds is not None:
            # own-frame predictions -> tau_j^(i) via the actors' relative SE(2)
            n = d["n_focal"]
            p_own = torch.from_numpy(self.preds[i][:n]).float()          # (n,T,2)
            pose = d["pose_t"].numpy()
            pn = torch.zeros_like(d["neighbor_traj"])
            for ii in range(n):
                ci, si_ = np.cos(pose[ii, 2]), np.sin(pose[ii, 2])
                for jj in range(n):
                    dyaw = pose[jj, 2] - pose[ii, 2]
                    cj, sj = np.cos(dyaw), np.sin(dyaw)
                    R = torch.tensor([[cj, -sj], [sj, cj]], dtype=torch.float32)
                    t = torch.tensor(d["neighbor_pos"][ii, jj].numpy())
                    pn[ii, jj] = p_own[jj] @ R.T + t
            pm = torch.ones_like(d["neighbor_traj_mask"])
            if self.traj_source == "pred":
                out["neighbor_traj"], out["neighbor_traj_mask"] = pn, pm
                out["self_traj"] = p_own
                out["self_traj_mask"] = torch.ones_like(d["self_traj_mask"])
            else:                                                        # 'sched'
                out["pred_neighbor_traj"], out["pred_neighbor_traj_mask"] = pn, pm
                out["pred_self_traj"] = p_own
        if cfg.build_global:
            out["B_glob"] = d["B_glob"].half()
            out["R_a2e"] = d["R_a2e"]
        for h in cfg.horizons:
            if cfg.build_global:
                out[f"Wg_{h}"] = d["Wg"][h].float()
            out[f"occ_tgt_{h}"] = d["occ_tgt"][h].half()
            out[f"flow_gt_{h}"] = d["flow_gt"][h]
            out[f"flow_mask_{h}"] = d["flow_mask"][h].half()
            out[f"cond_mask_{h}"] = d["cond_mask"][h].half()
            out[f"valid_{h}"] = d["valid"][h]
            out[f"W_{h}"] = d["W_self"][h].float()
            out[f"unwarp_{h}"] = d["unwarp"][h]
        # how much a neighbour actually moves in the focal frame (stratification)
        nt, np_ = d["neighbor_traj"], d["neighbor_pos"]
        disp = (nt[:, :, -1, :] - np_).norm(dim=-1)
        n = disp.shape[0]
        if n > 1:
            disp[torch.eye(n, dtype=torch.bool)] = 0
            out["nbr_motion"] = disp.max(1).values
        else:
            out["nbr_motion"] = torch.zeros(n)
        out["self_motion"] = d["self_traj"][:, -1, :].norm(dim=-1)
        return out


PAIRWISE_KEYS = ("neighbor_traj", "neighbor_traj_mask", "neighbor_pos", "relation_feats",
                 "pred_neighbor_traj", "pred_neighbor_traj_mask")
SCENE_KEYS = ("B_glob",)          # one per scene, not one per actor -> never padded


def collate(batch):
    """Pad the variable actor count to ``A`` and mark real slots in ``actor_mask``.

    Scenes have between 1 and 9 focal actors (ego + top-K present within range),
    and cross-actor attention is *within* a scene, so padding + a key-padding mask
    is what lets several scenes share a GPU step at all.
    """
    A = max(b["class_ids"].shape[0] for b in batch)
    out = {}
    for k in batch[0]:
        if k in ("idx", "sid"):
            continue
        if k in SCENE_KEYS:
            out[k] = torch.stack([b[k] for b in batch])
            continue
        pad = []
        for b in batch:
            t = b[k]
            n = t.shape[0]
            shape = list(t.shape)
            shape[0] = A
            if k in PAIRWISE_KEYS:
                shape[1] = A
            z = torch.zeros(shape, dtype=t.dtype)
            if k in PAIRWISE_KEYS:
                z[:n, :n] = t
            else:
                z[:n] = t
            pad.append(z)
        out[k] = torch.stack(pad)
    out["actor_mask"] = torch.stack(
        [torch.arange(A) < b["class_ids"].shape[0] for b in batch])
    out["idx"] = torch.tensor([b["idx"] for b in batch])
    out["sid"] = torch.tensor([b["sid"] for b in batch])
    return out


# ---------------------------------------------------------------------------
# system
# ---------------------------------------------------------------------------
class WMSystem(nn.Module):
    """Wraps the transition and its decoders; ``frame`` selects the design's Q3 arms.

    ``frame='agent'`` -- design A3+: one canonical local world per actor.
    ``frame='global'`` -- design A2: ONE ego-centric world for the whole scene,
        conditioned on exactly the same joint trajectories. Targets, sources and
        metric are identical; only the frame the model represents and predicts in
        differs, which is the controlled version of Q3 the v1 code did not have.
    """

    def __init__(self, cfg: SceneCfg, hidden=192, layers=4, heads=6, enc_stride=8,
                 use_class_adapter=True, use_neighbor_traj=True, use_self_traj=True,
                 use_occ_dec=True, frame="agent", separate="none",
                 in_channels=N_CHANNELS):
        super().__init__()
        self.cfg = cfg
        self.frame = frame
        self.in_channels = in_channels
        self.occ_key = "occ_src"          # stage 5 swaps in the detected raster
        # design 18.2 / A3-vs-A4: `separate` replaces the ONE shared transition with
        # independent per-group transitions (by CLASS: veh/ped/cyc, or by ROLE:
        # ego/surrounding). Each submodel is FULL-SIZED, so the separate arm gets a
        # K-fold parameter advantage in the transition -- if the shared model still
        # wins, the sharing claim survives the capacity confound the audit flagged;
        # per-group data starvation (a pedestrian model sees only pedestrians) is
        # then the measured phenomenon, not an artifact. Decoders stay shared so the
        # comparison isolates the TRANSITION. Submodels drop the class adapter
        # (each is group-specific already).
        self.separate = separate
        self.n_groups = {"none": 1, "class": N_CLASSES, "role": 2}[separate]

        def make_wm(with_adapter):
            return AgentCentricWorldModelV3(
                in_channels=in_channels, hidden=hidden, n_layers=layers, n_heads=heads,
                horizons=tuple(cfg.horizons), num_classes=N_CLASSES,
                traj_len=len(cfg.traj_offsets), hist_len=len(cfg.hist_offsets),
                relation_dim=10, enc_stride=enc_stride,
                use_class_adapter=with_adapter, use_neighbor_traj=use_neighbor_traj,
                use_self_traj=use_self_traj)

        if separate == "none":
            self.wm = make_wm(use_class_adapter)
        else:
            self.wm = nn.ModuleList([make_wm(False) for _ in range(self.n_groups)])
        n_up = int(math.log2(enc_stride))
        self.flow_dec = FlowDecoder(hidden, n_up=n_up)
        self.occ_dec = OccDecoder(hidden, n_up=n_up) if use_occ_dec else None

    def forward(self, b):
        if self.separate != "none":
            key = b["class_ids"] if self.separate == "class" else b["role_ids"]
            sel = key.reshape(-1)                                   # (B*A,)
            outs = [wm_k(
                b["U_t"].float(), b["self_traj"], b["neighbor_traj"], b["neighbor_pos"],
                b["class_ids"], b["relation_feats"], self.cfg.src_range,
                role_ids=b["role_ids"], self_traj_mask=b["self_traj_mask"],
                neighbor_traj_mask=b["neighbor_traj_mask"],
                hist_traj=b["hist_traj"], hist_mask=b["hist_mask"],
                actor_mask=b["actor_mask"]) for wm_k in self.wm]
            merged = {"_grid_hw": outs[0]["_grid_hw"]}
            for h in self.cfg.horizons:
                m = torch.zeros_like(outs[0][h])
                for k, o in enumerate(outs):
                    m = torch.where((sel == k)[:, None, None], o[h], m)
                merged[h] = m
            return merged
        if self.frame == "global":
            # focal axis of size 1 = the ego frame (actor 0); memory spans all actors
            zero = torch.zeros_like(b["class_ids"][:, :1])
            return self.wm(
                b["B_glob"].float()[:, None], b["self_traj"][:, :1],
                b["neighbor_traj"][:, :1], b["neighbor_pos"][:, :1],
                b["class_ids"][:, :1], b["relation_feats"][:, :1], self.cfg.glob_range,
                role_ids=b["role_ids"][:, :1], self_traj_mask=b["self_traj_mask"][:, :1],
                neighbor_traj_mask=b["neighbor_traj_mask"][:, :1],
                hist_traj=b["hist_traj"][:, :1], hist_mask=b["hist_mask"][:, :1],
                actor_mask=b["actor_mask"],
                mem_class_ids=b["class_ids"], mem_role_ids=b["role_ids"],
                self_index=zero)
        return self.wm(
            b["U_t"].float(), b["self_traj"], b["neighbor_traj"], b["neighbor_pos"],
            b["class_ids"], b["relation_feats"], self.cfg.src_range,
            role_ids=b["role_ids"], self_traj_mask=b["self_traj_mask"],
            neighbor_traj_mask=b["neighbor_traj_mask"],
            hist_traj=b["hist_traj"], hist_mask=b["hist_mask"],
            actor_mask=b["actor_mask"])


def soft_dice(p, t, eps=1.0):
    num = 2 * (p * t).sum((-2, -1)) + eps
    den = (p + t).sum((-2, -1)) + eps
    return 1 - num / den


def _decode(sys_, dec, out, b, h, cfg, tc):
    """Evaluate a decoded field at each TARGET cell's analytic source point.

    Agent-centric: the field lives in actor i's frame at t; sample it at ``W p'``.
    Joint-global: the field lives in the ego frame at t; sample it at ``Wg p'`` and
    rotate the resulting displacement into actor i's frame, so both arms produce a
    residual in exactly the same space and are warped by exactly the same code.
    """
    field = dec(out[h], out["_grid_hw"]).float()
    B, A = b["class_ids"].shape
    if sys_.frame == "global":
        q = analytic_source(b[f"Wg_{h}"].flatten(0, 1), tc)
        v = sample_field(field.repeat_interleave(A, dim=0), q, cfg.glob_range)
        if v.shape[1] == 2:                                   # displacement -> actor frame
            v = torch.einsum("nij,njhw->nihw", b["R_a2e"].flatten(0, 1).float(), v)
        return v, q
    q = analytic_source(b[f"W_{h}"].flatten(0, 1), tc)
    return sample_field(field, q, cfg.src_range), q


def decode_residual(sys_, out, b, h, cfg, tc):
    """Predicted residual displacement, evaluated at each TARGET cell's source point."""
    return _decode(sys_, sys_.flow_dec, out, b, h, cfg, tc)


def compute_losses(sys_, out, b, cfg, tc, lam_static=0.2, w_flow=1.0, w_occ=1.0, w_dec=0.5):
    """Flow + occupancy + auxiliary direct-decode loss.

    The dynamic and static regions are normalised SEPARATELY (design 12.6) rather
    than blended with one weight. Dynamic cells are ~3% of a crop, so a single
    ``1 + lambda*dyn`` weight still leaves >80% of the gradient mass pulling the
    residual to zero -- i.e. straight back to the analytic warp, which is exactly
    the static-copy shortcut this design is supposed to avoid.
    """
    occ_src = b[getattr(sys_, "occ_key", "occ_src")].float().flatten(0, 1)
    logs, total = {}, 0.0
    for h in cfg.horizons:
        res, q = decode_residual(sys_, out, b, h, cfg, tc)                   # (BA,2,Ht,Wt)
        gt = b[f"flow_gt_{h}"].flatten(0, 1).permute(0, 3, 1, 2).float()
        fm = b[f"flow_mask_{h}"].flatten(0, 1).float()
        vld = (b[f"valid_{h}"].flatten(0, 1) * b["actor_mask"].flatten(0, 1)).float()
        occ_t = b[f"occ_tgt_{h}"].flatten(0, 1).float()

        dyn = (gt.norm(dim=1) > 0.25).float() * fm * vld[:, None, None]
        sta = (1.0 - (gt.norm(dim=1) > 0.25).float()) * fm * vld[:, None, None]
        err = F.smooth_l1_loss(res, gt, beta=0.5, reduction="none").mean(1)
        l_dyn = (err * dyn).sum() / dyn.sum().clamp_min(1.0)
        l_sta = (err * sta).sum() / sta.sum().clamp_min(1.0)
        l_flow = l_dyn + lam_static * l_sta

        pred = warp_occupancy(occ_src, b[f"W_{h}"].flatten(0, 1), tc, cfg.src_range, res)
        l_occ = (soft_dice(pred, occ_t) * vld).sum() / vld.sum().clamp_min(1.0)

        total = total + w_flow * l_flow + w_occ * l_occ
        logs[f"fdyn/{h}"] = float(l_dyn.detach())
        logs[f"occ/{h}"] = float(l_occ.detach())
        if sys_.occ_dec is not None:
            logit = _decode(sys_, sys_.occ_dec, out, b, h, cfg, tc)[0][:, 0]
            l_dec = (F.binary_cross_entropy_with_logits(logit, occ_t, reduction="none")
                     .mean((-2, -1)) * vld).sum() / vld.sum().clamp_min(1.0)
            l_dec = l_dec + (soft_dice(logit.sigmoid(), occ_t) * vld).sum() / vld.sum().clamp_min(1.0)
            total = total + w_dec * l_dec
            logs[f"dec/{h}"] = float(l_dec.detach())
    return total, logs


def mix_scheduled(b, p: float):
    """Design Stage 3, Eq. tau_i^cond: per ACTOR i, keep the GT trajectory with
    probability ``p``, else substitute the predicted one -- consistently as both
    the actor's self-condition and its row in every focal's memory."""
    if "pred_neighbor_traj" not in b or p >= 1.0:
        return b
    nb = dict(b)
    B, A = b["class_ids"].shape
    take_gt = (torch.rand(B, A, device=b["class_ids"].device) < p)
    tg = take_gt[:, None, :, None, None]
    nb["neighbor_traj"] = torch.where(tg, b["neighbor_traj"], b["pred_neighbor_traj"])
    nb["neighbor_traj_mask"] = torch.where(tg[..., 0], b["neighbor_traj_mask"],
                                           b["pred_neighbor_traj_mask"])
    ts = take_gt[..., None, None]
    nb["self_traj"] = torch.where(ts, b["self_traj"], b["pred_self_traj"])
    nb["self_traj_mask"] = torch.where(ts[..., 0], b["self_traj_mask"],
                                       torch.ones_like(b["self_traj_mask"]))
    return nb


# ---------------------------------------------------------------------------
# conditioning perturbations (design 19.1-19.2), deterministic per scene
# ---------------------------------------------------------------------------
def perturb(b, mode, seed_base=EVAL_PERM_SEED):
    """Return a shallow copy of ``b`` with NEIGHBOUR trajectories perturbed.

    The focal's own trajectory (the diagonal j == i) is always left correct, so a
    measured drop is attributable to neighbour conditioning alone.
    """
    if mode == "correct":
        return b
    nb = dict(b)
    nt = b["neighbor_traj"].clone()
    nm = b["neighbor_traj_mask"].clone()
    npos = b["neighbor_pos"]
    B, A = nt.shape[:2]
    for s in range(B):
        n = int(b["actor_mask"][s].sum())
        if n <= 1:
            continue
        g = torch.Generator().manual_seed(seed_base + int(b["idx"][s]))
        perm = torch.randperm(n, generator=g).to(nt.device)
        if mode == "removed":
            nt[s, :, :n] = 0.0
            nm[s, :, :n] = 0.0
        elif mode == "shuffle_id":
            nt[s, :, :n] = nt[s, :, perm]
            nm[s, :, :n] = nm[s, :, perm]
        elif mode == "shuffle_disp":
            disp = nt[s, :, :n] - npos[s, :, :n, None, :]
            nt[s, :, :n] = npos[s, :, :n, None, :] + disp[:, perm]
            nm[s, :, :n] = nm[s, :, perm]
        else:
            raise ValueError(mode)
        ar = torch.arange(n, device=nt.device)
        nt[s, ar, ar] = b["neighbor_traj"][s, ar, ar]        # keep self correct
        nm[s, ar, ar] = b["neighbor_traj_mask"][s, ar, ar]
    nb["neighbor_traj"], nb["neighbor_traj_mask"] = nt, nm
    return nb


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def _iou(p, t):
    p = (p > 0.5).float(); t = (t > 0.5).float()
    return (p * t).sum((-2, -1)) / ((p + t) > 0).float().sum((-2, -1)).clamp_min(1)


@torch.no_grad()
def evaluate(sys_, loader, cfg, device, modes=("correct", "shuffle_id", "shuffle_disp", "removed")):
    sys_.eval()
    r0, r1, c0, c1 = cfg.tgt_slice()
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
    rows = []
    for b in loader:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
        occ_src = b[getattr(sys_, "occ_key", "occ_src")].float().flatten(0, 1)
        res_by_mode = {}
        for m in modes:
            out = sys_(perturb(b, m))
            res_by_mode[m] = {h: decode_residual(sys_, out, b, h, cfg, tc)[0]
                              for h in cfg.horizons}
            if m == modes[0]:
                res_by_mode["_outs_correct"] = out
        B, A = b["class_ids"].shape
        for h in cfg.horizons:
            W = b[f"W_{h}"].flatten(0, 1)
            occ_t = b[f"occ_tgt_{h}"].float().flatten(0, 1)
            gt = b[f"flow_gt_{h}"].flatten(0, 1).permute(0, 3, 1, 2).float()
            fm = b[f"flow_mask_{h}"].float().flatten(0, 1)
            cm = b[f"cond_mask_{h}"].float().flatten(0, 1) > 0.5
            dyn = (gt.norm(dim=1) > 0.25).float() * fm
            dyn_c = dyn * cm                       # moving AND trajectory-conditioned
            dyn_u = dyn * (~cm)                    # moving but NOT conditioned -> noise floor
            vld = (b[f"valid_{h}"].flatten(0, 1) * b["actor_mask"].flatten(0, 1)) > 0

            iou_static = _iou(occ_src[:, r0:r1, c0:c1], occ_t)
            iou_warp = _iou(warp_occupancy(occ_src, W, tc, cfg.src_range, None), occ_t)
            iou_gt = _iou(warp_occupancy(occ_src, W, tc, cfg.src_range, gt), occ_t)
            iou_dec = None
            if sys_.occ_dec is not None:
                out_c = res_by_mode.get("_outs_correct")
                if out_c is not None:
                    logit = _decode(sys_, sys_.occ_dec, out_c, b, h, cfg, tc)[0][:, 0]
                    iou_dec = _iou(logit.sigmoid(), occ_t)

            def masked_epe(res, msk):
                return ((res - gt).norm(dim=1) * msk).sum((-2, -1)) / msk.sum((-2, -1)).clamp_min(1)

            per_mode = {}
            for m in modes:
                res = res_by_mode[m][h] if m in res_by_mode else None
                per_mode[m] = dict(
                    iou=_iou(warp_occupancy(occ_src, W, tc, cfg.src_range, res), occ_t),
                    epe=masked_epe(res, dyn), epe_c=masked_epe(res, dyn_c),
                    epe_u=masked_epe(res, dyn_u), res=res)
            zero = torch.zeros_like(gt)
            epe0 = masked_epe(zero, dyn)             # analytic warp = zero residual
            epe0_c = masked_epe(zero, dyn_c)
            base = per_mode[modes[0]]["res"]
            for k in range(B * A):
                if not vld[k]:
                    continue
                s, a = k // A, k % A
                row = dict(scene=int(b["idx"][s]), sid=int(b["sid"][s]), actor=a, hor=h,
                           cls=int(b["class_ids"][s, a]), role=int(b["role_ids"][s, a]),
                           nbr_motion=float(b["nbr_motion"][s, a]),
                           self_motion=float(b["self_motion"][s, a]),
                           unwarp=float(b[f"unwarp_{h}"][s, a]),
                           dyn_cells=float(dyn[k].sum()), cond_cells=float(dyn_c[k].sum()),
                           iou_static=float(iou_static[k]), iou_warp=float(iou_warp[k]),
                           iou_gtflow=float(iou_gt[k]),
                           iou_dec=float(iou_dec[k]) if iou_dec is not None else -1.0,
                           epe_warp=float(epe0[k]), epe_warp_cond=float(epe0_c[k]))
                for m in modes:
                    row[f"iou_{m}"] = float(per_mode[m]["iou"][k])
                    row[f"epe_{m}"] = float(per_mode[m]["epe"][k])
                    row[f"epecond_{m}"] = float(per_mode[m]["epe_c"][k])
                    row[f"epeuncond_{m}"] = float(per_mode[m]["epe_u"][k])
                    row[f"resdiff_{m}"] = float((per_mode[m]["res"][k] - base[k]).abs().mean())
                row["res_mag"] = float(base[k].abs().mean())
                rows.append(row)
    return rows


def summarize(rows, cfg, title, fh=None):
    def emit(s=""):
        print(s, flush=True)
        if fh:
            fh.write(s + "\n")
    arr = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    # cluster on the nuScenes driving scene, not the keyframe (audit finding)
    scenes = arr["sid"] if "sid" in arr else arr["scene"]

    def boot(v, sc=None, n=2000, seed=0):
        """Resample SCENES (not samples): actors of one scene are correlated."""
        sc = scenes if sc is None else sc
        uniq = np.unique(sc)
        by = {u: np.where(sc == u)[0] for u in uniq}
        rng = np.random.RandomState(seed)
        ms = [v[np.concatenate([by[u] for u in rng.choice(uniq, len(uniq), True)])].mean()
              for _ in range(n)]
        return float(v.mean()), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

    def line(name, v, sc=None):
        m, lo, hi = boot(v, sc)
        star = "*" if lo > 0 else ("-" if hi < 0 else " ")
        return f"{name:<34}{m:>9.4f}  [{lo:+.4f},{hi:+.4f}]{star}"

    emit("\n" + "=" * 78)
    emit(f"{title}   (n={len(rows)} actor-horizons, {len(np.unique(scenes))} scenes)")
    emit("=" * 78)
    emit(f"{'occupancy IoU (higher=better)':<34}{'mean':>9}")
    for k, nm in [("iou_static", "static-copy (19.4)"), ("iou_warp", "analytic-warp baseline"),
                  ("iou_correct", "MODEL (correct traj)"),
                  ("iou_shuffle_id", "  nbr-shuffled (identity)"),
                  ("iou_shuffle_disp", "  nbr-shuffled (displacement)"),
                  ("iou_removed", "  nbr-removed"),
                  ("iou_dec", "direct occupancy decode (aux head)"),
                  ("iou_gtflow", "GT-flow ceiling")]:
        if k in arr and not (k == "iou_dec" and arr[k].max() < 0):
            emit(f"  {nm:<32}{arr[k].mean():>9.4f}")
    emit("\nPAIRED differences, scene-level bootstrap 95% CI  (* = CI strictly > 0)")
    emit("  " + line("model - static-copy", arr["iou_correct"] - arr["iou_static"]))
    emit("  " + line("model - analytic-warp", arr["iou_correct"] - arr["iou_warp"]))
    for m, nm in [("shuffle_id", "model - nbr-shuffled(id)"),
                  ("shuffle_disp", "model - nbr-shuffled(disp)"),
                  ("removed", "model - nbr-removed")]:
        if f"iou_{m}" in arr:
            emit("  " + line(nm, arr["iou_correct"] - arr[f"iou_{m}"]))
    emit("\nflow endpoint error on MOVING cells (m, lower=better).")
    emit("  'cond' = cells of actors the model was given a trajectory for; 'uncond' = the rest,")
    emit("  which no input can explain and which therefore bounds what any arm can achieve.")
    emit(f"  {'arm':<24}{'all':>10}{'cond':>10}{'uncond':>10}")
    emit(f"  {'analytic-warp (res=0)':<24}{arr['epe_warp'].mean():>10.4f}"
         f"{arr['epe_warp_cond'].mean():>10.4f}{'':>10}")
    for m in ["correct", "shuffle_id", "shuffle_disp", "removed"]:
        if f"epe_{m}" in arr:
            emit(f"  {m:<24}{arr['epe_' + m].mean():>10.4f}"
                 f"{arr['epecond_' + m].mean():>10.4f}{arr['epeuncond_' + m].mean():>10.4f}")
    if "epecond_correct" in arr:
        emit("  " + line("EPE(cond): shuffled(disp) - correct  [>0 means the model uses tau_j]",
                         arr["epecond_shuffle_disp"] - arr["epecond_correct"]))
        emit("  " + line("EPE(cond): analytic-warp - correct",
                         arr["epe_warp_cond"] - arr["epecond_correct"]))
    emit(f"\nresponse magnitudes  |res|={arr['res_mag'].mean():.4f} m   "
         + "  ".join(f"|res-res_{m}|={arr['resdiff_' + m].mean():.4f}"
                     for m in ["shuffle_id", "shuffle_disp", "removed"] if f"resdiff_{m}" in arr))
    emit(f"headroom used: (model-warp)/(gtflow-warp) = "
         f"{(arr['iou_correct'].mean() - arr['iou_warp'].mean()) / max(arr['iou_gtflow'].mean() - arr['iou_warp'].mean(), 1e-9):.3f}")

    emit("\nper horizon:")
    emit(f"  {'h':<6}{'static':>9}{'warp':>9}{'model':>9}{'shuf(d)':>9}{'gtflow':>9}{'unwarp':>9}")
    for h in cfg.horizons:
        m = arr["hor"] == h
        emit(f"  {h * 0.5:<6.1f}{arr['iou_static'][m].mean():>9.4f}{arr['iou_warp'][m].mean():>9.4f}"
             f"{arr['iou_correct'][m].mean():>9.4f}{arr['iou_shuffle_disp'][m].mean():>9.4f}"
             f"{arr['iou_gtflow'][m].mean():>9.4f}{arr['unwarp'][m].mean():>9.4f}")

    emit("\nper focal class / role (design Q7):")
    emit(f"  {'group':<14}{'n':>7}{'warp':>9}{'model':>9}{'shuf(d)':>9}{'gain':>9}")
    groups = [("ego", arr["role"] == 1)] + \
             [(CLASS_NAMES[c], (arr["cls"] == c) & (arr["role"] == 0)) for c in range(N_CLASSES)]
    for nm, m in groups:
        if m.sum() == 0:
            continue
        emit(f"  {nm:<14}{int(m.sum()):>7}{arr['iou_warp'][m].mean():>9.4f}"
             f"{arr['iou_correct'][m].mean():>9.4f}{arr['iou_shuffle_disp'][m].mean():>9.4f}"
             f"{(arr['iou_correct'][m] - arr['iou_warp'][m]).mean():>+9.4f}")

    inter = arr["nbr_motion"] > 3.0
    if inter.sum() > 20:
        emit(f"\nINTERACTION subset (a neighbour moves > 3 m in the focal frame), n={int(inter.sum())}")
        sc_i = scenes[inter]
        emit("  " + line("model - analytic-warp",
                         (arr["iou_correct"] - arr["iou_warp"])[inter], sc_i))
        emit("  " + line("model - nbr-shuffled(disp)",
                         (arr["iou_correct"] - arr["iou_shuffle_disp"])[inter], sc_i))
    emit("=" * 78)
    return arr


# ---------------------------------------------------------------------------
def gate_checks(sys_, batch, cfg, device, tag):
    """Fail loudly on the failure modes that invalidated the previous run."""
    sys_.eval()
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)
    h0 = cfg.horizons[0]
    with torch.no_grad():
        out = sys_(batch)
        health = activation_health(sys_.flow_dec, (out[h0], out["_grid_hw"]))
        res_c, _ = decode_residual(sys_, out, batch, h0, cfg, tc)
        out_s = sys_(perturb(batch, "shuffle_disp"))
        res_s, _ = decode_residual(sys_, out_s, batch, h0, cfg, tc)
    dead = [k for k, v in health.items() if v < 1e-6]
    sens = float((res_c - res_s).abs().mean())
    print(f"[gate:{tag}] activation frac>0: "
          + ", ".join(f"{k}={v:.2f}" for k, v in health.items())
          + f" | dead={dead} | traj-sensitivity |dres|={sens:.5f}", flush=True)
    return dict(dead=dead, sensitivity=sens, health=health)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/agent_world_oracle/v2_train.pkl")
    ap.add_argument("--val", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--enc-stride", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-train", type=int, default=-1)
    ap.add_argument("--limit-val", type=int, default=900)
    ap.add_argument("--eval-every", type=int, default=0, help="quick val probe every N epochs")
    ap.add_argument("--probe-scenes", type=int, default=120)
    ap.add_argument("--no-class-adapter", action="store_true")
    ap.add_argument("--no-neighbor-traj", action="store_true")
    ap.add_argument("--no-self-traj", action="store_true")
    ap.add_argument("--no-occ-dec", action="store_true")
    ap.add_argument("--rel-velocity", action="store_true",
                    help="put history-derived relative velocity in r_ij (design Sec. 8)")
    ap.add_argument("--frame", default="agent", choices=["agent", "global"],
                    help="'global' = design A2 joint-global controlled baseline (Q3)")
    ap.add_argument("--separate", default="none", choices=["none", "class", "role"],
                    help="design 18.2: independent transition per class/role (A3 vs A4)")
    ap.add_argument("--traj-source", default="gt", choices=["gt", "pred", "sched"],
                    help="design Stage 3: condition on GT, predicted, or scheduled mix")
    ap.add_argument("--pred-train", default=None, help="pred_train.npz from train_motion_v6")
    ap.add_argument("--pred-val", default=None, help="pred_val.npz from train_motion_v6")
    ap.add_argument("--init-from", default=None,
                    help="warm-start weights; with --epochs 0 this is evaluation-only")
    ap.add_argument("--vad-cache-train", default=None,
                    help="stage 5: extract_vad_feats dir for the train split")
    ap.add_argument("--vad-cache-val", default=None)
    ap.add_argument("--vad-pkl-train", default="data/nuscenes/vad_nuscenes_infos_temporal_train.pkl")
    ap.add_argument("--vad-pkl-val", default="data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
    ap.add_argument("--occ-source", default="gt", choices=["gt", "det"],
                    help="stage 5: warp source = GT raster or VAD detections (deployment)")
    ap.add_argument("--small-window", action="store_true",
                    help="oracle inputs but stage-5 windows (the perception-gap control)")
    ap.add_argument("--window", default="small", choices=["small", "fwd"],
                    help="stage-5 crop geometry: symmetric ('small') or the "
                         "forward-shifted planner window ('fwd', see stage5_data)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    stage5 = args.vad_cache_train is not None
    if stage5:
        from agent_world.stage5_data import Stage5Dataset, WINDOWS
        cfg = WINDOWS[args.window](rel_velocity=args.rel_velocity)
        tr = Stage5Dataset(args.train, args.vad_cache_train, args.vad_pkl_train,
                           cfg, args.limit_train)
        va = Stage5Dataset(args.val, args.vad_cache_val, args.vad_pkl_val,
                           cfg, args.limit_val)
        va_pred = None
    else:
        if args.small_window:
            from agent_world.stage5_data import WINDOWS
            cfg = WINDOWS[args.window](rel_velocity=args.rel_velocity)
        else:
            cfg = SceneCfg(rel_velocity=args.rel_velocity, build_global=args.frame == "global")
        tr_source = "sched" if args.traj_source == "sched" else args.traj_source
        tr = SceneDataset(args.train, cfg, args.limit_train,
                          pred_path=args.pred_train, traj_source=tr_source)
        va = SceneDataset(args.val, cfg, args.limit_val)     # eval defaults to GT conditioning
        va_pred = None
        if args.pred_val:
            va_pred = SceneDataset(args.val, cfg, args.limit_val,
                                   pred_path=args.pred_val, traj_source="pred")
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True, drop_last=True,
                       persistent_workers=args.workers > 0)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       collate_fn=collate, pin_memory=True,
                       persistent_workers=args.workers > 0)
    probe = torch.utils.data.Subset(va, range(min(args.probe_scenes, len(va))))
    dl_probe = DataLoader(probe, batch_size=args.batch, shuffle=False, num_workers=2,
                          collate_fn=collate)

    sys_ = WMSystem(cfg, args.hidden, args.layers, args.heads, args.enc_stride,
                    use_class_adapter=not args.no_class_adapter,
                    use_neighbor_traj=not args.no_neighbor_traj,
                    use_self_traj=not args.no_self_traj,
                    use_occ_dec=not args.no_occ_dec, frame=args.frame,
                    separate=args.separate,
                    in_channels=256 if stage5 else N_CHANNELS).to(device)
    if stage5 and args.occ_source == "det":
        sys_.occ_key = "occ_src_det"
    if args.init_from:
        sys_.load_state_dict(torch.load(args.init_from, map_location="cpu")["model"])
        print(f"warm-started from {args.init_from}", flush=True)
    n_par = sum(p.numel() for p in sys_.parameters())
    print(f"arm={args.tag or 'full'} seed={args.seed} params={n_par/1e6:.2f}M "
          f"train={len(tr)} val={len(va)} device={device}", flush=True)

    opt = torch.optim.AdamW(sys_.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps = args.epochs * max(len(dl_tr), 1)
    warm = max(int(0.05 * steps), 50)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda"))
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)

    first = next(iter(dl_va))
    first = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in first.items()}
    gate0 = gate_checks(sys_, first, cfg, device, "init")

    log_path = os.path.join(args.out, "train.log")
    fh = open(log_path, "a")
    t0 = time.time()
    for ep in range(args.epochs):
        sys_.train()
        # design Stage 3 schedule: early p=1 (all GT), late p=0 (all predicted)
        p_gt = 1.0 - ep / max(args.epochs - 1, 1) if args.traj_source == "sched" else 1.0
        agg, nb = {}, 0
        for b in dl_tr:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            if args.traj_source == "sched":
                b = mix_scheduled(b, p_gt)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out = sys_(b)
            out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            loss, logs = compute_losses(sys_, out, b, cfg, tc)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(sys_.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            agg["grad_norm"] = agg.get("grad_norm", 0.0) + float(gn)
            nb += 1
        msg = (f"ep {ep+1:>3}/{args.epochs} lr {sched.get_last_lr()[0]:.2e} "
               + " ".join(f"{k} {v/max(nb,1):.4f}" for k, v in sorted(agg.items()))
               + f" | {time.time()-t0:.0f}s")
        if args.eval_every and ((ep + 1) % args.eval_every == 0) and ep + 1 < args.epochs:
            r = evaluate(sys_, dl_probe, cfg, device, modes=("correct", "shuffle_disp"))
            a_ = {k: np.array([x[k] for x in r]) for k in r[0]}
            msg += (f"\n     val: warp {a_['iou_warp'].mean():.4f} model {a_['iou_correct'].mean():.4f}"
                    f" shuf {a_['iou_shuffle_disp'].mean():.4f} gt {a_['iou_gtflow'].mean():.4f}"
                    f" | EPE {a_['epe_correct'].mean():.3f} |res| {a_['res_mag'].mean():.3f}")
            sys_.train()
        print(msg, flush=True); fh.write(msg + "\n"); fh.flush()

    gate1 = gate_checks(sys_, first, cfg, device, "final")
    torch.save({"model": sys_.state_dict(), "args": vars(args)},
               os.path.join(args.out, "ckpt.pth"))

    rows = evaluate(sys_, dl_va, cfg, device)
    with open(os.path.join(args.out, "eval_rows.json"), "w") as f:
        json.dump(rows, f)
    arr = summarize(rows, cfg, f"ORACLE WORLD MODEL v6 -- arm={args.tag or 'full'} seed={args.seed}", fh)
    np.savez(os.path.join(args.out, "eval.npz"), **arr)
    if va_pred is not None:
        dl_vp = DataLoader(va_pred, batch_size=args.batch, shuffle=False,
                           num_workers=args.workers, collate_fn=collate, pin_memory=True)
        rows_p = evaluate(sys_, dl_vp, cfg, device)
        json.dump(rows_p, open(os.path.join(args.out, "eval_rows_predcond.json"), "w"))
        summarize(rows_p, cfg,
                  f"SAME ARM under PREDICTED-trajectory conditioning (Stage 3 gap)", fh)
    json.dump(dict(gate_init=gate0, gate_final=gate1, args=vars(args)),
              open(os.path.join(args.out, "gates.json"), "w"), indent=2, default=str)
    fh.close()

    if gate1["dead"]:
        print(f"\n!! GATE FAILED: dead activations in the flow decoder: {gate1['dead']}")
    if gate1["sensitivity"] <= 1e-6:
        print("\n!! GATE FAILED: output does not respond to the trajectory condition")


if __name__ == "__main__":
    main()
