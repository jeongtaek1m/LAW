"""Oracle validation experiment for the agent-centric shared world model.

Purpose (per the request): NOT final E2E performance, but an isolated test on
REAL nuScenes data of whether the agent-centric shared world model is valid.
Runs four comparisons:

  1. Learned WM            vs  static-copy
  2. Correct trajectory    vs  shuffled trajectory
  3. Joint global-BEV WM   vs  agent-centric local-BEV WM
  4. Fully shared WM       vs  shared backbone + class-conditioned adapter

Targets are built from REAL future box annotations (instance-matched via the
nuScenes API in :mod:`.oracle_builder`), rasterizing the full future scene +
static map and cropping into the focal actor's FUTURE frame (design 10.2).

Run (inside the ``vad`` env; needs a cache from oracle_builder.py)::

    CUDA_VISIBLE_DEVICES=2 python projects/mmdet3d_plugin/agent_world/run_oracle.py \
        --cache data/agent_world_oracle/cache_train.pkl --epochs 40
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import torch

from projects.mmdet3d_plugin.agent_world.oracle_dataset import build_scene_tensors, BevCfg, _to_frame_boxes
from projects.mmdet3d_plugin.agent_world.rasterizer import rasterize_bev
from projects.mmdet3d_plugin.agent_world.world_model import AgentCentricWorldModel, awm_loss
from projects.mmdet3d_plugin.agent_world.global_world_model import (
    GlobalPatchTeacher, JointGlobalWorldModel, pos_to_patch_index,
)
from projects.mmdet3d_plugin.agent_world.geometry import ego_to_agent_matrix, transform_points

HID = 128
DYN_LAMBDA = 4.0              # dynamic-region weighting strength (design 12.6)


def neighbor_traj_from(fut_ego, poses):
    """(N,T,2) ego(t) futures + (N,3) poses -> (N,N,T,2) tau_j^(i)."""
    N = poses.shape[0]
    out = torch.zeros(N, N, fut_ego.shape[1], 2, device=fut_ego.device)
    for i in range(N):
        Te2a = ego_to_agent_matrix(poses[i, 0], poses[i, 1], poses[i, 2]).float().to(fut_ego.device)
        out[i] = transform_points(Te2a, fut_ego)
    return out


def dyn_weight(in_tok, tgt_tok):
    """Per-token dynamic weight: upweight tokens whose future differs from present (design 12.6)."""
    ch = (tgt_tok - in_tok).norm(dim=-1)                 # (N,K)
    ch = ch / (ch.mean() + 1e-6)
    return 1.0 + DYN_LAMBDA * ch
LOCAL_GRID = (4, 12)          # 48 local tokens
GLOBAL_GRID = (10, 10)        # 100 global tokens
CLASS_NAMES = ["vehicle", "pedestrian", "cyclist"]


def global_future_egot(scene, cfg, o):
    """Future scene rasterized in ego(t) frame + focal future positions in ego(t)."""
    frames = scene["frames"]
    et0, ey0 = frames[0]["ego_t"], frames[0]["ego_yaw"]
    fr = frames[o]
    boxes = _to_frame_boxes(fr["boxes"], et0, ey0)                    # future boxes in ego(t)
    from projects.mmdet3d_plugin.agent_world.oracle_dataset import _map_in_frame
    mp = _map_in_frame(scene["map_polys"], et0, ey0, cfg.use_map)
    Bf = rasterize_bev(boxes, fr["groups"], cfg.bev_range, cfg.bev_hw, mp)
    pos = []
    for inst in scene["focal_inst"]:
        if inst in fr["inst"]:
            j = fr["inst"].index(inst)
            pos.append(_to_frame_boxes(fr["boxes"][j:j + 1], et0, ey0)[0, :2])
        else:
            pos.append([1e6, 1e6])  # off-grid -> clamped, masked by valid
    return Bf, torch.tensor(np.array(pos), dtype=torch.float32)


def precompute(scenes, cfg, local_teacher, global_teacher, device):
    """Per-scene compact bundles of frozen-teacher tokens + conditioning."""
    bundles = []
    t0 = time.time()
    for si, scene in enumerate(scenes):
        d = build_scene_tensors(scene, cfg)
        N = d["n_focal"]
        if N == 0:
            continue
        with torch.no_grad():
            in_tok = local_teacher(d["U_t"].to(device))                       # (N,48,H)
            tgt_tok = {o: local_teacher(d["U_future"][o].to(device)) for o in cfg.horizon_offsets}
            gtok = global_teacher(d["B_t"][None].to(device))[0]               # (100,H)
            gtgt, gpos = {}, {}
            for o in cfg.horizon_offsets:
                Bf, pos = global_future_egot(scene, cfg, o)
                gtgt[o] = global_teacher(Bf[None].to(device))[0]
                gpos[o] = pos.to(device)
        dw = {o: dyn_weight(in_tok, tgt_tok[o]) for o in cfg.horizon_offsets}
        bundles.append(dict(
            N=N, in_tok=in_tok, tgt_tok=tgt_tok, dw=dw,
            self_traj=d["self_traj"].to(device), neighbor_traj=d["neighbor_traj"].to(device),
            fut_ego=d["fut_ego"].to(device), poses=d["focal_pose_t"].to(device),
            rel=d["relation_feats"].to(device),
            cls=d["class_ids"].to(device), valid=d["valid"],
            gtok=gtok, gtgt=gtgt, gpos=gpos,
            pos_t=d["focal_pose_t"][:, :2].to(device),
        ))
        if (si + 1) % 100 == 0:
            print(f"  precomputed {len(bundles)} scenes ({time.time()-t0:.0f}s)", flush=True)
    return bundles


def valid_mask(b, o, device):
    return b["valid"][o].to(device)


# ----------------------- agent-centric WM -----------------------
def train_agent_centric(bundles, cfg, device, epochs, use_adapter, seed=0):
    torch.manual_seed(seed)
    wm = AgentCentricWorldModel(
        in_channels=7, hidden=HID, n_tokens=LOCAL_GRID[0] * LOCAL_GRID[1],
        n_interaction_layers=2, n_heads=4, horizons=tuple(cfg.horizon_offsets),
        num_classes=3, traj_len=len(cfg.traj_offsets), relation_dim=10,
        use_class_adapter=use_adapter).to(device)
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    dummy = torch.zeros(1, 7, 4, 4, device=device)
    for ep in range(epochs):
        wm.train()
        for b in bundles:
            N = b["N"]
            out = wm(dummy.expand(N, 7, 4, 4), b["self_traj"], b["cls"], b["rel"],
                     neighbor_traj=b["neighbor_traj"], tokens=b["in_tok"])
            loss = 0.0
            for o in cfg.horizon_offsets:
                loss = loss + awm_loss(out[o], b["tgt_tok"][o], valid_mask(b, o, device),
                                       dyn_weight=b["dw"][o])
            opt.zero_grad(); loss.backward(); opt.step()
    return wm


@torch.no_grad()
def eval_agent_centric(wm, bundles, cfg, device):
    wm.eval()
    dummy = torch.zeros(1, 7, 4, 4, device=device)
    agg = dict(model=[], static=[], shuffled=[], removed=[])
    per_class = {c: {"model": [], "static": []} for c in range(3)}
    for b in bundles:
        N = b["N"]
        out = wm(dummy.expand(N, 7, 4, 4), b["self_traj"], b["cls"], b["rel"],
                 neighbor_traj=b["neighbor_traj"], tokens=b["in_tok"])
        # faithful shuffle: tau_i <- tau_{pi(i)} (permute actor identities, recompute)
        perm = torch.randperm(N, device=device)
        nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
        st_s = nt_s[torch.arange(N), torch.arange(N)]
        out_s = wm(dummy.expand(N, 7, 4, 4), st_s, b["cls"], b["rel"],
                   neighbor_traj=nt_s, tokens=b["in_tok"])
        # removal diagnostic (19.1): zero the trajectories
        z = torch.zeros_like(b["self_traj"]); zn = torch.zeros_like(b["neighbor_traj"])
        out_z = wm(dummy.expand(N, 7, 4, 4), z, b["cls"], b["rel"],
                   neighbor_traj=zn, tokens=b["in_tok"])
        for o in cfg.horizon_offsets:
            m = valid_mask(b, o, device)
            tgt = b["tgt_tok"][o]; w = b["dw"][o]
            agg["model"].append(awm_loss(out[o], tgt, m, dyn_weight=w).item())
            agg["static"].append(awm_loss(b["in_tok"], tgt, m, dyn_weight=w).item())
            agg["shuffled"].append(awm_loss(out_s[o], tgt, m, dyn_weight=w).item())
            agg["removed"].append(awm_loss(out_z[o], tgt, m, dyn_weight=w).item())
            for c in range(3):
                mc = m * (b["cls"] == c).float()
                if mc.sum() > 0:
                    per_class[c]["model"].append(awm_loss(out[o], tgt, mc, dyn_weight=w).item())
                    per_class[c]["static"].append(awm_loss(b["in_tok"], tgt, mc, dyn_weight=w).item())
    return agg, per_class


# ----------------------- joint global WM -----------------------
def train_global(bundles, cfg, device, epochs, seed=0):
    torch.manual_seed(seed)
    jg = JointGlobalWorldModel(hidden=HID, grid=GLOBAL_GRID, n_layers=3, n_heads=4,
                               traj_len=len(cfg.traj_offsets), num_classes=3).to(device)
    opt = torch.optim.Adam(jg.parameters(), lr=1e-3)
    for ep in range(epochs):
        jg.train()
        for b in bundles:
            loss = 0.0
            for o in cfg.horizon_offsets:
                pred = jg(b["gtok"], b["pos_t"], b["self_traj"], b["cls"])
                idx = pos_to_patch_index(b["gpos"][o], cfg.bev_range, GLOBAL_GRID)
                m = valid_mask(b, o, device)
                loss = loss + awm_loss(pred[idx], b["gtgt"][o][idx], m)
            opt.zero_grad(); loss.backward(); opt.step()
    return jg


def _neighbourhood_patches(pos_xy, cfg, half=30.0):
    """Flat global-patch indices within a ±half box around pos (ego(t) frame)."""
    x_min, x_max, y_min, y_max = cfg.bev_range
    g0, g1 = GLOBAL_GRID
    def col(x):
        return int(np.clip((x - x_min) / (x_max - x_min) * g1, 0, g1 - 1))
    def row(y):
        return int(np.clip((y - y_min) / (y_max - y_min) * g0, 0, g0 - 1))
    c0, c1 = col(pos_xy[0] - half), col(pos_xy[0] + half)
    r0, r1 = row(pos_xy[1] - half), row(pos_xy[1] + half)
    return [r * g1 + c for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


@torch.no_grad()
def eval_global(jg, bundles, cfg, device):
    jg.eval()
    model_errs, static_errs = [], []
    for b in bundles:
        pred = jg(b["gtok"], b["pos_t"], b["self_traj"], b["cls"])       # (G,hidden)
        for o in cfg.horizon_offsets:
            tgt = b["gtgt"][o]
            ch = (tgt - b["gtok"]).norm(dim=-1)
            gdw = 1.0 + DYN_LAMBDA * ch / (ch.mean() + 1e-6)             # (G,)
            for i in range(b["N"]):
                if b["valid"][o][i] == 0:
                    continue
                idxs = _neighbourhood_patches(b["pos_t"][i].tolist(), cfg)
                idx = torch.tensor(idxs, device=device)
                mo = awm_loss(pred[idx][None], tgt[idx][None], dyn_weight=gdw[idx][None]).item()
                so = awm_loss(b["gtok"][idx][None], tgt[idx][None], dyn_weight=gdw[idx][None]).item()
                model_errs.append(mo); static_errs.append(so)
    return mean(model_errs) / (mean(static_errs) + 1e-9), mean(model_errs), mean(static_errs)


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    cfg = BevCfg()
    scenes = pickle.load(open(args.cache, "rb"))["scenes"]
    print(f"loaded {len(scenes)} scenes")

    torch.manual_seed(0)
    local_teacher = GlobalPatchTeacher(7, HID, cfg.local_hw, LOCAL_GRID).to(device)
    global_teacher = GlobalPatchTeacher(7, HID, cfg.bev_hw, GLOBAL_GRID).to(device)

    t0 = time.time()
    bundles = precompute(scenes, cfg, local_teacher, global_teacher, device)
    print(f"precomputed {len(bundles)} scene bundles ({time.time()-t0:.0f}s)")
    n_val = max(1, int(len(bundles) * args.val_frac))
    train_b, val_b = bundles[:-n_val], bundles[-n_val:]
    n_actor = sum(b["N"] for b in bundles)
    print(f"train scenes={len(train_b)}, val scenes={len(val_b)}, total focal actors={n_actor}")

    # --- agent-centric WM WITH class adapter (A5) ---
    print("\n[train] agent-centric WM + class adapter ...")
    wm_ad = train_agent_centric(train_b, cfg, device, args.epochs, use_adapter=True)
    agg_ad, pc_ad = eval_agent_centric(wm_ad, val_b, cfg, device)

    # --- agent-centric WM WITHOUT class adapter (A4, fully shared) ---
    print("[train] agent-centric WM fully-shared (no adapter) ...")
    wm_ns = train_agent_centric(train_b, cfg, device, args.epochs, use_adapter=False)
    agg_ns, pc_ns = eval_agent_centric(wm_ns, val_b, cfg, device)

    # --- joint global BEV WM (A2) ---
    print("[train] joint global-BEV WM ...")
    jg = train_global(train_b, cfg, device, args.epochs)
    ratio_jg, jg_m, jg_s = eval_global(jg, val_b, cfg, device)

    m_model, m_static = mean(agg_ad["model"]), mean(agg_ad["static"])
    m_shuf, m_rm = mean(agg_ad["shuffled"]), mean(agg_ad["removed"])
    ratio_ac = m_model / (m_static + 1e-9)
    print("\n" + "=" * 66)
    print("ORACLE VALIDATION RESULTS  (dynamic-region weighted; val split)")
    print("=" * 66)
    print("\n[1] Learned WM vs static-copy")
    print(f"    learned WM     : {m_model:.4f}")
    print(f"    static-copy    : {m_static:.4f}")
    print(f"    -> beats static-copy: {m_model < m_static}  (improve {100*(m_static-m_model)/m_static:.1f}%)")
    print("\n[2] Correct vs shuffled / removed trajectory (design 19.1-19.2)")
    print(f"    correct traj   : {m_model:.4f}")
    print(f"    shuffled traj  : {m_shuf:.4f}  (degradation {100*(m_shuf-m_model)/m_model:+.1f}%)")
    print(f"    removed  traj  : {m_rm:.4f}  (degradation {100*(m_rm-m_model)/m_model:+.1f}%)  [diagnostic]")
    print(f"    -> uses trajectory (correct < shuffled, design 19.2): {m_model < m_shuf}")
    print("\n[3] Joint global-BEV WM vs agent-centric local WM")
    print(f"    (normalized dynamic error = model/static at focal neighbourhood; lower=better)")
    print(f"    joint global   : {ratio_jg:.4f}   (model {jg_m:.4f} / static {jg_s:.4f})")
    print(f"    agent-centric  : {ratio_ac:.4f}   (model {m_model:.4f} / static {m_static:.4f})")
    print(f"    -> agent-centric better: {ratio_ac < ratio_jg}")
    print("\n[4] Fully-shared WM vs shared+class-adapter (per-class future error)")
    print(f"    {'class':<12}{'shared':>10}{'+adapter':>10}{'static':>10}{'adapter gain':>14}")
    for c in range(3):
        s_ns = mean(pc_ns[c]["model"]); s_ad = mean(pc_ad[c]["model"]); st = mean(pc_ad[c]["static"])
        gain = 100 * (s_ns - s_ad) / s_ns if s_ns == s_ns and s_ns > 0 else float("nan")
        print(f"    {CLASS_NAMES[c]:<12}{s_ns:>10.4f}{s_ad:>10.4f}{st:>10.4f}{gain:>13.1f}%")
    print("=" * 66)


if __name__ == "__main__":
    main()
