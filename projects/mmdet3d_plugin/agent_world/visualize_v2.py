"""Visual coordinate validation + qualitative world-model output (design Sec. 23 Priority 1).

The Section 30 checklist asks for these by eye, not only numerically:
  * visualize the global BEV and the actor-local crop
  * verify the actor is at the centre and its heading is canonicalized
  * verify the current and future local crops correspond to the SAME actor
  * visually overlay the transformed trajectories

Renders one figure per scene:

  row 1  global ego BEV, focal actors boxed and numbered
  row 2  U_{i,t} for each focal actor, with tau_j^(i) overlaid (design Sec. 8)
  row 3  for one horizon: target occupancy | analytic warp | GT-flow warp |
         model prediction (if --ckpt is given)

Run::

    python projects/mmdet3d_plugin/agent_world/visualize_v2.py \
        --cache data/agent_world_oracle/v2_val.pkl --out work_dirs/agentwm/v6/figs \
        --ckpt work_dirs/agentwm/v6/full/ckpt.pth
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent_world.oracle_dataset_v2 import (
    EGO_INST, SceneCfg, _boxes_to_frame, _cell_centres, _frame_scene,
    _polys_to_frame, build_scene_tensors_v2,
)
from agent_world.rasterizer_v2 import (
    CH_CYC, CH_DRIVABLE, CH_DYN, CH_PED, CH_PEDX, CH_STATIC, CH_VEH, rasterize_bev,
)
from agent_world.world_model_v3 import warp_occupancy


def composite(bev: torch.Tensor) -> np.ndarray:
    """8-channel raster -> RGB. Map is grey, vehicles blue, pedestrians red, cyclists green."""
    b = bev.numpy()
    h, w = b.shape[1:]
    img = np.ones((h, w, 3), np.float32)
    img *= (1 - 0.12 * b[CH_DRIVABLE])[..., None]
    img -= 0.18 * b[CH_PEDX][..., None] * np.array([0.0, 0.3, 0.6])
    img -= 0.35 * b[CH_STATIC][..., None] * np.array([0.4, 0.4, 0.0])
    img -= b[CH_VEH][..., None] * np.array([0.65, 0.35, 0.0])
    img -= b[CH_PED][..., None] * np.array([0.0, 0.7, 0.7])
    img -= b[CH_CYC][..., None] * np.array([0.7, 0.0, 0.7])
    return np.clip(img, 0, 1)


def m2p(xy, rng, hw):
    x0, x1, y0, y1 = rng
    h, w = hw
    return ((np.asarray(xy)[..., 0] - x0) / (x1 - x0) * (w - 1),
            (np.asarray(xy)[..., 1] - y0) / (y1 - y0) * (h - 1))


def draw(ax, img, title, rng, hw):
    ax.imshow(img, origin="lower", interpolation="nearest")
    ax.set_title(title, fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    cx, cy = m2p([[0.0, 0.0]], rng, hw)
    ax.plot(cx, cy, "k+", ms=9, mew=1.4)          # the actor's own origin


def render(scene, d, cfg, out_png, model_res=None, horizon=None, map_polys=None):
    horizon = horizon or cfg.horizons[-1]
    n = min(d["n_focal"], 5)
    cols = max(n, 4)
    fig = plt.figure(figsize=(3.1 * cols, 3.1 + 2 * 3.1 / 3 + 1.2))
    gs = fig.add_gridspec(3, cols, hspace=0.3, wspace=0.06,
                          height_ratios=[3.0, 1.0, 1.0])

    # ---- row 1: global ego BEV -------------------------------------------
    f0 = scene["frames"][0]
    bg, gg, kg = _frame_scene(f0)
    pose0 = d["pose_t"][0].numpy()
    bl = _boxes_to_frame(bg, pose0)
    mp = None
    if map_polys is not None:
        mp = {k: _polys_to_frame(map_polys.get(k, []), pose0)
              for k in ("drivable", "divider", "ped_crossing")}
    ax = fig.add_subplot(gs[0, :2])
    B = rasterize_bev(bl, gg, cfg.glob_range, cfg.glob_hw, mp)
    draw(ax, composite(B), "global BEV in ego(t) frame — focal actors numbered",
         cfg.glob_range, cfg.glob_hw)
    for i in range(d["n_focal"]):
        p = d["neighbor_pos"][0, i].numpy()
        px, py = m2p([p], cfg.glob_range, cfg.glob_hw)
        ax.plot(px, py, "o", ms=5, mfc="none", mec="k", mew=1.2)
        ax.annotate(f"{i}{'(ego)' if scene['focal_inst'][i] == EGO_INST else ''}",
                    (px[0], py[0]), fontsize=6, color="k",
                    xytext=(3, 3), textcoords="offset points")
    # trajectories of all focal actors in the ego frame
    for i in range(d["n_focal"]):
        tx, ty = m2p(d["neighbor_traj"][0, i].numpy(), cfg.glob_range, cfg.glob_hw)
        ax.plot(tx, ty, "-", lw=0.9, alpha=0.85)

    ax2 = fig.add_subplot(gs[0, 2:4])
    ax2.axis("off")
    ax2.text(0.0, 0.95, f"scene {scene['token'][:12]}…\nfocal actors: {d['n_focal']}\n"
                        f"input window {cfg.src_range} @0.5 m\n"
                        f"target window {cfg.tgt_range} @0.5 m\n"
                        f"horizon shown: {horizon*cfg.dt:.1f} s",
             fontsize=8, va="top", family="monospace")

    # ---- row 2: per-actor canonical local BEV at t ------------------------
    for i in range(n):
        ax = fig.add_subplot(gs[1, i])
        cls = ["veh", "ped", "cyc"][int(d["class_ids"][i])]
        role = "EGO" if d["role_ids"][i] == 1 else cls
        draw(ax, composite(d["U_t"][i]), f"U_{{{i},t}}  [{role}] — actor at centre, heading +x",
             cfg.src_range, cfg.src_hw)
        for j in range(d["n_focal"]):
            tr = d["neighbor_traj"][i, j].numpy()
            tx, ty = m2p(tr, cfg.src_range, cfg.src_hw)
            ax.plot(tx, ty, "-", lw=1.0, alpha=0.9, color="k" if j == i else None)
            px, py = m2p([d["neighbor_pos"][i, j].numpy()], cfg.src_range, cfg.src_hw)
            ax.plot(px, py, ".", ms=4, color="k")

    # ---- row 3: target vs baselines vs model ------------------------------
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float()
    i = int(np.argmax([float(d["occ_tgt"][horizon][k].sum()) for k in range(d["n_focal"])]))
    tgt = d["occ_tgt"][horizon][i]
    warp = warp_occupancy(d["occ_src"], d["W_self"][horizon], tc, cfg.src_range, None)[i]
    gtw = warp_occupancy(d["occ_src"], d["W_self"][horizon], tc, cfg.src_range,
                         d["flow_gt"][horizon].permute(0, 3, 1, 2))[i]
    panels = [(tgt, f"TARGET  U*_{{{i},t+{horizon*cfg.dt:.0f}s}}  (self excluded)"),
              (warp, "analytic warp (focal ego-motion only)"),
              (gtw, "GT residual flow (ceiling)")]
    if model_res is not None:
        pred = warp_occupancy(d["occ_src"], d["W_self"][horizon], tc, cfg.src_range,
                              model_res)[i]
        panels.append((pred, "MODEL (analytic warp + predicted residual)"))
    for k, (im, t) in enumerate(panels):
        ax = fig.add_subplot(gs[2, k])
        draw(ax, 1.0 - im.numpy()[..., None].repeat(3, -1), t, cfg.tgt_range, cfg.tgt_hw)
    fig.savefig(out_png, dpi=135, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--out", default="work_dirs/agentwm/v6/figs")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    blob = pickle.load(open(args.cache, "rb"))
    cfg = SceneCfg(build_global=True)

    sys_ = None
    if args.ckpt:
        from agent_world.train_v6 import WMSystem, collate, decode_residual
        ck = torch.load(args.ckpt, map_location="cpu")
        a = ck["args"]
        sys_ = WMSystem(SceneCfg(rel_velocity=a.get("rel_velocity", False),
                                 build_global=a.get("frame", "agent") == "global"),
                        a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                        use_class_adapter=not a["no_class_adapter"],
                        use_neighbor_traj=not a["no_neighbor_traj"],
                        use_self_traj=not a["no_self_traj"],
                        use_occ_dec=not a["no_occ_dec"],
                        frame=a.get("frame", "agent")).to(args.device).eval()
        sys_.load_state_dict(ck["model"])

    # prefer scenes with genuine interaction to make the figures informative
    picked, i = [], 0
    while len(picked) < args.n and i < len(blob["scenes"]):
        d = build_scene_tensors_v2(blob["scenes"][i], blob["map_store"], cfg)
        if d and d["n_focal"] >= 4:
            mv = (d["neighbor_traj"][:, :, -1, :] - d["neighbor_pos"]).norm(dim=-1)
            if float(mv.max()) > 8.0:
                picked.append((i, d))
        i += 1

    for idx, d in picked:
        res = None
        if sys_ is not None:
            from agent_world.train_v6 import SceneDataset, collate, decode_residual
            ds = SceneDataset(args.cache, sys_.cfg, idx + 1)
            b = collate([ds[idx]])
            b = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.no_grad():
                out = sys_(b)
                tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(args.device)
                res = decode_residual(sys_, out, b, cfg.horizons[-1], sys_.cfg, tc)[0].cpu()
        png = os.path.join(args.out, f"scene_{idx:05d}.png")
        render(blob["scenes"][idx], d, cfg, png, model_res=res,
               map_polys=blob["map_store"].get(blob["scenes"][idx]["map_key"]))
        print("wrote", png, flush=True)


if __name__ == "__main__":
    main()
