"""Exp E -- ablation that fixes trajectory-conditioning (comp 2), per the plan:

    static-copy -> current WM -> + region-factored loss (B)
                -> + correct-vs-shuffled ranking (C) -> + strong injection (D)

Reports, on the DYNAMIC region (design's real claim), with bootstrap CIs:
  All / Dynamic error, and Correct / Removed / Shuffled dynamic error, plus the
  conditioning sensitivity S_traj = ||u_correct - u_shuffled||. Pass criteria:
  E_correct^dyn < E_shuffled^dyn, E_correct^dyn < E_removed^dyn, and S_traj > 0.

Fixes (per review): the trajectory is the SOLE motion signal (velocity zeroed in
relations, done in oracle_dataset); removed/shuffled are used ONLY as negative
conditions in the ranking loss (never as positive training targets, which would
teach trajectory-invariance).

Run: CUDA_VISIBLE_DEVICES=2 python projects/mmdet3d_plugin/agent_world/run_oracle_v2.py \
        --cache data/agent_world_oracle/cache_train.pkl --epochs 45
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from projects.mmdet3d_plugin.agent_world.oracle_dataset import BevCfg
from projects.mmdet3d_plugin.agent_world.world_model import AgentCentricWorldModel, awm_loss
from projects.mmdet3d_plugin.agent_world.world_model_v2 import AgentCentricWorldModelV2
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.run_oracle import HID, LOCAL_GRID, neighbor_traj_from, mean
from projects.mmdet3d_plugin.agent_world.diagnose_oracle import precompute

RANK_MARGIN = 0.02
RANK_LAMBDA = 1.0
REGION_W = {0: 0.3, 1: 0.1, 2: 0.0, 3: 1.0}   # bg / map / focal(excluded) / dynamic


def region_weight(region):
    w = torch.zeros(region.shape, dtype=torch.float, device=region.device)
    for r, val in REGION_W.items():
        w[region == r] = val
    return w


def is_v2(m):
    return isinstance(m, AgentCentricWorldModelV2)


def run_model(model, b, dummy, self_traj, neighbor_traj):
    if is_v2(model):
        return model(b["in_tok"], self_traj, neighbor_traj, b["cls"], b["rel"])
    N = b["N"]
    return model(dummy.expand(N, 7, 4, 4), self_traj, b["cls"], b["rel"],
                 neighbor_traj=neighbor_traj, tokens=b["in_tok"])


def build_model(arch, device, use_adapter=True):
    if arch == "v2":
        return AgentCentricWorldModelV2(
            in_channels=7, hidden=HID, n_tokens=LOCAL_GRID[0] * LOCAL_GRID[1],
            n_layers=3, n_heads=4, horizons=(2, 4, 6), num_classes=3, traj_len=6,
            relation_dim=10, use_class_adapter=use_adapter).to(device)
    return AgentCentricWorldModel(
        in_channels=7, hidden=HID, n_tokens=LOCAL_GRID[0] * LOCAL_GRID[1],
        n_interaction_layers=2, n_heads=4, horizons=(2, 4, 6), num_classes=3,
        traj_len=6, relation_dim=10, use_class_adapter=use_adapter).to(device)


def train_variant(bundles, cfg, device, epochs, arch, region_loss, ranking, seed=0):
    torch.manual_seed(seed)
    model = build_model(arch, device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    dummy = torch.zeros(1, 7, 4, 4, device=device)
    for ep in range(epochs):
        model.train()
        for b in bundles:
            N = b["N"]
            out = run_model(model, b, dummy, b["self_traj"], b["neighbor_traj"])
            loss = 0.0
            for o in cfg.horizon_offsets:
                v = b["valid"][o].to(device)
                w = region_weight(b["region"]) if region_loss else b["dw"][o]
                loss = loss + awm_loss(out[o], b["tgt_tok"][o], v, dyn_weight=w)
            if ranking:
                perm = torch.randperm(N, device=device)
                nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
                st_s = nt_s[torch.arange(N), torch.arange(N)]
                out_s = run_model(model, b, dummy, st_s, nt_s)
                for o in cfg.horizon_offsets:
                    dynm = ((b["region"] == 3).float() * b["valid"][o].to(device)[:, None])
                    if dynm.sum() < 1:
                        continue
                    dp = awm_loss(out[o], b["tgt_tok"][o], dynm)
                    dm = awm_loss(out_s[o], b["tgt_tok"][o], dynm)
                    loss = loss + RANK_LAMBDA * F.relu(RANK_MARGIN + dp - dm)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def eval_variant(model, bundles, cfg, device):
    if model is not None:
        model.eval()
    dummy = torch.zeros(1, 7, 4, 4, device=device)
    per_scene = dict(all=[], dyn_c=[], dyn_s=[], dyn_z=[], s_traj=[])
    for b in bundles:
        N = b["N"]
        out = run_model(model, b, dummy, b["self_traj"], b["neighbor_traj"]) if model else None
        perm = torch.randperm(N, device=device)
        nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
        st_s = nt_s[torch.arange(N), torch.arange(N)]
        out_s = run_model(model, b, dummy, st_s, nt_s) if model else None
        z = torch.zeros_like(b["self_traj"]); zn = torch.zeros_like(b["neighbor_traj"])
        out_z = run_model(model, b, dummy, z, zn) if model else None
        a_all, a_c, a_s, a_z, a_st = [], [], [], [], []
        for o in cfg.horizon_offsets:
            v = b["valid"][o].to(device)
            tgt = b["tgt_tok"][o]
            dynm = (b["region"] == 3).float() * v[:, None]
            allm = v
            base = b["in_tok"]
            pc = out[o] if model else base
            ps = out_s[o] if model else base
            pz = out_z[o] if model else base
            a_all.append(awm_loss(pc, tgt, allm).item())
            if dynm.sum() >= 1:
                a_c.append(awm_loss(pc, tgt, dynm).item())
                a_s.append(awm_loss(ps, tgt, dynm).item())
                a_z.append(awm_loss(pz, tgt, dynm).item())
                if model:
                    du = (F.normalize(pc, dim=-1) - F.normalize(ps, dim=-1)).norm(dim=-1)
                    dmask = (b["region"] == 3)
                    if dmask.any():
                        a_st.append(du[dmask].mean().item())
        per_scene["all"].append(mean(a_all)); per_scene["dyn_c"].append(mean(a_c))
        per_scene["dyn_s"].append(mean(a_s)); per_scene["dyn_z"].append(mean(a_z))
        per_scene["s_traj"].append(mean(a_st) if a_st else 0.0)
    return per_scene


def boot_ci(vals, n=1000, seed=0):
    v = np.array([x for x in vals if x == x])
    if len(v) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
    ap.add_argument("--epochs", type=int, default=45)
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
    print(f"precomputed {len(bundles)} ({time.time()-t0:.0f}s); train {len(train_b)} val {len(val_b)}")

    variants = [
        ("static-copy",        None,  None, None),
        ("current WM (v1)",    "v1",  False, False),
        ("+ region loss (B)",  "v1",  True,  False),
        ("+ ranking (C)",      "v1",  True,  True),
        ("+ strong inject (D)","v2",  True,  True),
    ]
    rows = []
    for name, arch, rl, rk in variants:
        if arch is None:
            ps = eval_variant(None, val_b, cfg, device)
        else:
            print(f"[train] {name} ...", flush=True)
            m = train_variant(train_b, cfg, device, args.epochs, arch, rl, rk)
            ps = eval_variant(m, val_b, cfg, device)
        rows.append((name, ps))

    print("\n" + "=" * 92)
    print("EXP E -- TRAJECTORY-CONDITIONING FIX ABLATION (dynamic region; mean [95% CI]; lower=better)")
    print("=" * 92)
    hdr = f"{'variant':<22}{'All':>10}{'Dyn correct':>16}{'Dyn shuffled':>16}{'Dyn removed':>15}{'S_traj':>9}"
    print(hdr)
    for name, ps in rows:
        a, _, _ = boot_ci(ps["all"])
        c, cl, ch = boot_ci(ps["dyn_c"])
        s, sl, sh = boot_ci(ps["dyn_s"])
        z, zl, zh = boot_ci(ps["dyn_z"])
        st = mean(ps["s_traj"])
        flag = ""
        if name != "static-copy":
            uses = (c < s) and (c < z)
            flag = "  <-- uses traj" if uses else ""
        print(f"{name:<22}{a:>10.4f}{c:>10.4f}[{cl:.3f},{ch:.3f}]"
              f"{s:>8.4f}[{sl:.3f},{sh:.3f}]{z:>9.4f}{st:>9.4f}{flag}")
    print("=" * 92)
    print("Pass: Dyn correct < Dyn shuffled AND < Dyn removed (CIs separated), S_traj > 0.")


if __name__ == "__main__":
    main()
