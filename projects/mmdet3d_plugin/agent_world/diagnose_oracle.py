"""Experiment A -- diagnose WHY the converged oracle WM ignores the trajectory.

Before changing any modelling code, measure on the converged agent-centric WM:

  1. Region-wise error (map / focal / dynamic-actor / background) for
     correct / shuffled / removed trajectories -- is a dynamic-region signal
     being diluted by static map + background?
  2. Conditioning sensitivity  S_traj = || U_hat_correct - U_hat_shuffled ||
     (overall and in the dynamic region). ~0 => the network ignores tau.
  3. Trajectory-encoder gradient flow vs the backbone -- does gradient reach
     the trajectory pathway at all?
  4. Dynamic-token ratio and its share of the (dyn-weighted) loss.

Run:  CUDA_VISIBLE_DEVICES=2 python projects/mmdet3d_plugin/agent_world/diagnose_oracle.py \
        --cache data/agent_world_oracle/cache_train.pkl --epochs 50
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

from projects.mmdet3d_plugin.agent_world.oracle_dataset import build_scene_tensors, BevCfg
from projects.mmdet3d_plugin.agent_world.rasterizer import CH_OCC, CH_DRIVABLE, CH_DIVIDER, CH_PEDX
from projects.mmdet3d_plugin.agent_world.world_model import AgentCentricWorldModel, awm_loss
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.run_oracle import (
    HID, LOCAL_GRID, neighbor_traj_from, dyn_weight, train_agent_centric, mean,
)

REGION_NAMES = {0: "background", 1: "map", 2: "focal", 3: "dynamic"}


def region_labels(U_t, U_future, cfg):
    """Per-token region label (N, K): 0 bg, 1 map, 2 focal, 3 dynamic-actor."""
    g0, g1 = LOCAL_GRID
    pool = nn.AdaptiveAvgPool2d((g0, g1))
    occ_t = pool(U_t[:, CH_OCC:CH_OCC + 1])[:, 0]                     # (N,g0,g1)
    mp = pool(U_t[:, [CH_DRIVABLE, CH_DIVIDER, CH_PEDX]]).amax(1)
    change = torch.zeros_like(occ_t)
    for o in cfg.horizon_offsets:
        occ_f = pool(U_future[o][:, CH_OCC:CH_OCC + 1])[:, 0]
        change = torch.maximum(change, (occ_f - occ_t).abs())
    N = occ_t.shape[0]
    lab = torch.zeros(N, g0, g1, dtype=torch.long)
    lab[mp > 0.1] = 1
    lab[change > 0.1] = 3
    for r in (g0 // 2 - 1, g0 // 2):
        for c in (g1 // 2 - 1, g1 // 2):
            lab[occ_t[:, r, c] > 0.1, r, c] = 2
    return lab.reshape(N, g0 * g1)


def precompute(scenes, cfg, teacher, device):
    bundles = []
    for scene in scenes:
        d = build_scene_tensors(scene, cfg)
        N = d["n_focal"]
        if N == 0:
            continue
        with torch.no_grad():
            in_tok = teacher(d["U_t"].to(device))
            tgt = {o: teacher(d["U_future"][o].to(device)) for o in cfg.horizon_offsets}
        dw = {o: dyn_weight(in_tok, tgt[o]) for o in cfg.horizon_offsets}
        bundles.append(dict(
            N=N, in_tok=in_tok, tgt_tok=tgt, dw=dw,
            self_traj=d["self_traj"].to(device), neighbor_traj=d["neighbor_traj"].to(device),
            fut_ego=d["fut_ego"].to(device), poses=d["focal_pose_t"].to(device),
            rel=d["relation_feats"].to(device), cls=d["class_ids"].to(device),
            valid=d["valid"], region=region_labels(d["U_t"], d["U_future"], cfg).to(device),
        ))
    return bundles


def masked_err(pred, tgt, mask, dw=None):
    if mask.sum() == 0:
        return float("nan")
    return awm_loss(pred, tgt, mask.float(), dyn_weight=dw).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    cfg = BevCfg()
    scenes = pickle.load(open(args.cache, "rb"))["scenes"]
    torch.manual_seed(0)
    teacher = GlobalPatchTeacher(7, HID, cfg.local_hw, LOCAL_GRID).to(device)

    t0 = time.time()
    bundles = precompute(scenes, cfg, teacher, device)
    n_val = max(1, int(len(bundles) * 0.2))
    train_b, val_b = bundles[:-n_val], bundles[-n_val:]
    print(f"precomputed {len(bundles)} scenes ({time.time()-t0:.0f}s); "
          f"train {len(train_b)} val {len(val_b)}")

    print(f"[train] agent-centric WM + adapter, {args.epochs} epochs ...")
    wm = train_agent_centric(train_b, cfg, device, args.epochs, use_adapter=True)
    wm.eval()
    dummy = torch.zeros(1, 7, 4, 4, device=device)

    # ---------- 1 & 2 : region-wise error + conditioning sensitivity ----------
    reg_err = {r: {"correct": [], "shuffled": [], "removed": []} for r in range(4)}
    s_traj_all, s_traj_dyn = [], []
    dyn_tok_frac, dyn_loss_share = [], []
    with torch.no_grad():
        for b in val_b:
            N = b["N"]
            out = wm(dummy.expand(N, 7, 4, 4), b["self_traj"], b["cls"], b["rel"],
                     neighbor_traj=b["neighbor_traj"], tokens=b["in_tok"])
            perm = torch.randperm(N, device=device)
            nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
            st_s = nt_s[torch.arange(N), torch.arange(N)]
            out_s = wm(dummy.expand(N, 7, 4, 4), st_s, b["cls"], b["rel"],
                       neighbor_traj=nt_s, tokens=b["in_tok"])
            z = torch.zeros_like(b["self_traj"]); zn = torch.zeros_like(b["neighbor_traj"])
            out_z = wm(dummy.expand(N, 7, 4, 4), z, b["cls"], b["rel"],
                       neighbor_traj=zn, tokens=b["in_tok"])
            for o in cfg.horizon_offsets:
                m = b["valid"][o].to(device).bool()[:, None].expand(N, out[o].shape[1])
                reg = b["region"]
                tgt = b["tgt_tok"][o]
                for r in range(4):
                    rm = m & (reg == r)
                    reg_err[r]["correct"].append(masked_err(out[o], tgt, rm))
                    reg_err[r]["shuffled"].append(masked_err(out_s[o], tgt, rm))
                    reg_err[r]["removed"].append(masked_err(out_z[o], tgt, rm))
                # S_traj = ||u_correct - u_shuffled|| (per token, normalized features)
                du = (torch.nn.functional.normalize(out[o], dim=-1)
                      - torch.nn.functional.normalize(out_s[o], dim=-1)).norm(dim=-1)  # (N,K)
                s_traj_all.append(du.mean().item())
                dynm = (reg == 3)
                if dynm.any():
                    s_traj_dyn.append(du[dynm].mean().item())
                    dyn_tok_frac.append(dynm.float().mean().item())
                    # share of dyn-weighted loss from dynamic tokens
                    w = b["dw"][o]
                    tot = w.sum().clamp_min(1e-6)
                    dyn_loss_share.append((w * dynm.float()).sum().item() / tot.item())

    # ---------- 3 : gradient flow into the trajectory pathway ----------
    wm.zero_grad(set_to_none=True)
    wm.train()
    nb = 0
    for b in train_b[:16]:
        N = b["N"]
        out = wm(dummy.expand(N, 7, 4, 4), b["self_traj"], b["cls"], b["rel"],
                 neighbor_traj=b["neighbor_traj"], tokens=b["in_tok"])
        loss = 0.0
        for o in cfg.horizon_offsets:
            loss = loss + awm_loss(out[o], b["tgt_tok"][o], b["valid"][o].to(device), dyn_weight=b["dw"][o])
        loss.backward(); nb += 1

    def gnorm(module):
        g = [p.grad.norm().item() for p in module.parameters() if p.grad is not None]
        return float(np.sqrt(np.sum(np.square(g)))) if g else 0.0

    g_traj = gnorm(wm.traj_encoder)
    g_inter = gnorm(wm.inter_attn) + gnorm(wm.rel_proj)
    g_backbone = gnorm(wm.backbone)
    g_heads = sum(gnorm(h) for h in wm.horizon_heads.values())

    # ---------- report ----------
    print("\n" + "=" * 68)
    print("EXPERIMENT A -- DIAGNOSIS OF THE CONVERGED ORACLE WM")
    print("=" * 68)
    print("\n[1] Region-wise normalized error (dyn-weighted OFF here; raw per region)")
    print(f"    {'region':<12}{'correct':>10}{'shuffled':>10}{'removed':>10}{'corr<shuf?':>12}")
    for r in range(4):
        c, s, z = mean(reg_err[r]["correct"]), mean(reg_err[r]["shuffled"]), mean(reg_err[r]["removed"])
        print(f"    {REGION_NAMES[r]:<12}{c:>10.4f}{s:>10.4f}{z:>10.4f}{str(c < s):>12}")
    print("\n[2] Conditioning sensitivity  S_traj = ||u_correct - u_shuffled||")
    print(f"    overall        : {mean(s_traj_all):.5f}")
    print(f"    dynamic region : {mean(s_traj_dyn):.5f}")
    print(f"    -> {'IGNORES trajectory (S~0)' if mean(s_traj_all) < 1e-3 else 'responds to trajectory'}")
    print("\n[3] Gradient norm by pathway (single accumulated backward)")
    print(f"    traj_encoder   : {g_traj:.4e}")
    print(f"    interaction    : {g_inter:.4e}")
    print(f"    backbone       : {g_backbone:.4e}")
    print(f"    horizon_heads  : {g_heads:.4e}")
    print(f"    -> traj/backbone ratio: {g_traj/(g_backbone+1e-12):.3e}")
    print("\n[4] Dynamic-token ratio & loss share")
    print(f"    dynamic tokens : {100*mean(dyn_tok_frac):.1f}% of valid tokens")
    print(f"    dyn-weighted loss share from dynamic tokens: {100*mean(dyn_loss_share):.1f}%")
    print("=" * 68)


if __name__ == "__main__":
    main()
