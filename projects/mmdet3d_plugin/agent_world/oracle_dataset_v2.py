"""Oracle scene -> world-model tensors, v2.

Rewritten against :mod:`.oracle_builder_v2` caches. What changed and why:

**1. Local BEVs are rasterized DIRECTLY in each actor's canonical frame.**
v1 rasterized a 200x200 ego BEV and then ``grid_sample``-cropped it, so every
local latent was a rotated resample of an already-quantized raster (double
quantization; a 1.7 m wide pedestrian survives poorly). Since the oracle's source
of truth is the annotation set, rasterizing directly in the actor frame is exact
and cheaper. ``crop_warp_local_bev`` stays the path for a *learned* BEV, and
:mod:`.tests.test_oracle_v2` checks the two agree.

**2. Input context is larger than the prediction window.**
Design Sec. 7.3 sets the local world to 60 x 20 m. That is kept as the
*prediction/target* window, but the *input* crop is 96 x 32 m. Otherwise the
analytic-warp baseline is handicapped by content that enters the 60 x 20 m window
from outside it, which would show up as a fake "the world model beats the warp"
effect. ``unwarpable_ratio`` reports how much target mass still has no source
(design Risk 4: "report valid crop ratio").

**3. A dense GROUND-TRUTH residual-flow target is constructed analytically.**
For a target cell occupied at t+h by instance j, the material point's position at
time t is exactly ``T_{i(t)<-j(t)} T_{j(t+h)<-i(t+h)} p'``. Supervising this
turns a badly-conditioned "warp a sparse binary map until the IoU improves"
objective (whose gradient vanishes wherever occupancy is locally flat -- a very
plausible reason the earlier flow runs collapsed) into a dense, well-posed
regression. It also makes the trajectory-conditioning diagnostic sharp: the model
sees a *single* time step, so a neighbour's motion is knowable ONLY from the
conditioning trajectories.

**4. Self is excluded from the target.** The focal's own box sits at the local
origin by construction, so leaving it in the target rewards a constant.

**5. Per-step trajectory validity masks** instead of v1's silent "hold the last
known pose", which fabricated a stationary future for agents that left the scene.
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

from agent_world.geometry import pairwise_relation_features
from agent_world.rasterizer_v2 import (


    N_CHANNELS, N_CLASSES, _fill_boxes, _metric_to_pix, box_corners, rasterize_bev,
)

def _meshgrid_ij(a, b):
    """torch.meshgrid with 'ij' indexing, portable across torch versions.

    torch 1.9 (the mmdet env, where the image backbone lives) has no ``indexing``
    kwarg but already defaults to 'ij'; torch 2.x warns unless it is passed.
    """
    try:
        return torch.meshgrid(a, b, indexing="ij")
    except TypeError:
        return torch.meshgrid(a, b)


EGO_INST = "__EGO__"
EGO_L, EGO_W, EGO_BOX_DX = 4.084, 1.730, 1.40


@dataclass
class SceneCfg:
    """Geometry / horizon configuration.

    ``src_*`` is the model INPUT window, ``tgt_*`` the prediction window (design
    Sec. 7.3's 60 x 20 m). Both are 0.5 m/cell (design Sec. 28).

    Ranges name the FIRST and LAST cell CENTRES (the convention used by
    :mod:`.geometry`, :mod:`.rasterizer_v2` and ``grid_sample(align_corners=True)``
    alike). Picking them so the spacing is exactly 0.5 m makes the target grid a
    perfectly aligned sub-grid of the source grid -- otherwise the crop is offset
    by ~0.1 m, which is a tenth of the thing being measured.
    """
    src_range: tuple = (-47.75, 47.75, -15.75, 15.75)     # covers 96 x 32 m
    src_hw: tuple = (64, 192)
    tgt_range: tuple = (-29.75, 29.75, -9.75, 9.75)       # covers 60 x 20 m (design 7.3)
    tgt_hw: tuple = (40, 120)
    horizons: List[int] = field(default_factory=lambda: [2, 4, 8])       # 1, 2, 4 s
    traj_offsets: List[int] = field(default_factory=lambda: list(range(1, 9)))
    hist_offsets: List[int] = field(default_factory=lambda: [-2, -1])
    use_map: bool = True
    # Design Sec. 8 puts relative velocity in r_ij. With it, a constant-velocity
    # extrapolation explains most neighbour motion and the trajectory-conditioning
    # diagnostic (Sec. 19.1-19.2) loses its bite. Default off for the diagnostic
    # arms; the "full information" arm turns it on.
    rel_velocity: bool = False
    dt: float = 0.5                                                      # s per keyframe offset
    # Joint-global baseline (design Q3 / A2): one ego-centric BEV instead of one
    # canonical crop per actor. Same targets, same sources, same metric -- only the
    # frame the world model represents and predicts in differs.
    build_global: bool = False
    glob_range: tuple = (-47.75, 47.75, -47.75, 47.75)                   # covers 96 x 96 m
    glob_hw: tuple = (192, 192)

    def tgt_slice(self):
        """Index range of the target window inside the source grid."""
        sx0, sx1, sy0, sy1 = self.src_range
        tx0, tx1, ty0, ty1 = self.tgt_range
        sh, sw = self.src_hw
        c0 = int(round((tx0 - sx0) / (sx1 - sx0) * sw))
        c1 = c0 + self.tgt_hw[1]
        r0 = int(round((ty0 - sy0) / (sy1 - sy0) * sh))
        r1 = r0 + self.tgt_hw[0]
        return r0, r1, c0, c1


# ---------------------------------------------------------------------------
# pose / box helpers
# ---------------------------------------------------------------------------
def _ego_box(ego_t, ego_yaw):
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    return np.array([ego_t[0] + c * EGO_BOX_DX, ego_t[1] + s * EGO_BOX_DX,
                     ego_yaw, EGO_L, EGO_W], np.float64)


def actor_box_global(frame, actor_key) -> Optional[np.ndarray]:
    """Global box ``(x, y, yaw, l, w)`` of an actor in a frame, or None if absent."""
    if actor_key == EGO_INST:
        return _ego_box(frame["ego_t"], frame["ego_yaw"])
    idx = np.where(frame["inst"] == actor_key)[0]
    if len(idx) == 0:
        return None
    return frame["boxes"][idx[0]].astype(np.float64)


def _se2(pose) -> np.ndarray:
    """3x3 SE(2) local->global for ``pose=(x, y, yaw)`` (numpy; the torch version
    in :mod:`.geometry` allocates per-scalar tensors and dominated the profile)."""
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], np.float64)


def _se2_inv(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    out = np.eye(3)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ T[:2, 2]
    return out


def _boxes_to_frame(boxes_g: np.ndarray, pose) -> np.ndarray:
    """Global boxes (M,5) -> the metric frame with origin/heading ``pose=(x,y,yaw)``."""
    if len(boxes_g) == 0:
        return boxes_g.reshape(0, 5).astype(np.float64)
    x, y, yaw = pose
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s], [s, c]], np.float64)
    out = boxes_g.astype(np.float64).copy()
    out[:, :2] = (boxes_g[:, :2].astype(np.float64) - np.array([x, y])) @ R.T
    out[:, 2] = boxes_g[:, 2].astype(np.float64) - yaw
    return out


def _polys_to_frame(polys, pose):
    x, y, yaw = pose
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s], [s, c]], np.float64)
    return [((p[:, :2].astype(np.float64) - np.array([x, y])) @ R.T).astype(np.float32) for p in polys]


def _frame_scene(frame, ego_extra=True):
    """All boxes of a frame in GLOBAL coords, with the ego appended as a vehicle box.

    Returns ``(boxes (M,5), groups (M,), inst_keys (M,))`` where ``inst_keys`` uses
    :data:`EGO_INST` for the ego row so that focal actors index uniformly.
    """
    boxes, groups = frame["boxes"].astype(np.float64), frame["groups"].astype(np.int64)
    keys = list(frame["inst"].astype(np.int64))
    if ego_extra:
        boxes = np.concatenate([boxes, _ego_box(frame["ego_t"], frame["ego_yaw"])[None]], 0)
        groups = np.concatenate([groups, np.array([0], np.int64)])       # ego is a VEHICLE
        keys = keys + [EGO_INST]
    return boxes, groups, keys


def _cell_centres(rng, hw, device=None, dtype=torch.float64):
    """(H, W, 2) metric centres of a BEV grid under the module convention."""
    x0, x1, y0, y1 = rng
    H, W = hw
    xs = torch.linspace(x0, x1, W, device=device, dtype=dtype)
    ys = torch.linspace(y0, y1, H, device=device, dtype=dtype)
    gy, gx = _meshgrid_ij(ys, xs)
    return torch.stack([gx, gy], dim=-1)


def _index_map(boxes, rng, hw):
    """Painter's-algorithm instance-index raster: 0 = free, ``k+1`` = ``boxes[k]``.

    Large boxes are drawn first so a small actor standing on/next to a large one
    wins the cell -- otherwise a bus would claim the pedestrian's cells and the
    GT flow there would follow the wrong actor.
    """
    import cv2
    H, W = hw
    out = np.zeros((H, W), np.int32)
    for k in np.argsort([-(b[3] * b[4]) for b in boxes]):
        col, row = _metric_to_pix(*box_corners(*boxes[k]).T, rng, hw)
        pts = np.stack([col, row], -1).round().astype(np.int32)
        cv2.fillConvexPoly(out, pts, int(k) + 1)
    return out


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def build_scene_tensors_v2(scene, map_store, cfg: SceneCfg = None) -> Optional[dict]:
    cfg = cfg or SceneCfg()
    frames = scene["frames"]
    f0 = frames[0]
    focal = list(scene["focal_inst"])
    N = len(focal)
    if N == 0:
        return None
    Tn = len(cfg.traj_offsets)
    Th = len(cfg.hist_offsets)

    map_polys_g = map_store.get(scene["map_key"]) if cfg.use_map else None

    # ---- focal poses at t and at each horizon (global) ----
    pose_t, class_ids, role_ids, size_lw = [], [], [], []
    boxes_all, groups_all, keys_all = _frame_scene(f0)
    key_row = {k: i for i, k in enumerate(keys_all)}
    for a in focal:
        b = actor_box_global(f0, a)
        assert b is not None, "focal actor must exist at t"
        pose_t.append(b[:3])
        size_lw.append(b[3:5])
        class_ids.append(0 if a == EGO_INST else int(groups_all[key_row[a]]))
        role_ids.append(1 if a == EGO_INST else 0)
    pose_t = np.stack(pose_t)                                            # (N,3) global
    class_ids = torch.tensor(class_ids, dtype=torch.long).clamp_(0, N_CLASSES - 1)
    role_ids = torch.tensor(role_ids, dtype=torch.long)
    size_lw = torch.tensor(np.stack(size_lw), dtype=torch.float32)

    # ---- input rasters U_{i,t} (design 7.3), directly in each actor frame ----
    U_t = torch.zeros(N, N_CHANNELS, *cfg.src_hw)
    occ_src = torch.zeros(N, *cfg.src_hw)                                 # analytic-warp source
    reach = abs(cfg.src_range[1]) + 15.0
    for i in range(N):
        bl = _boxes_to_frame(boxes_all, pose_t[i])
        near = np.linalg.norm(bl[:, :2], axis=1) < reach
        mp = None
        if map_polys_g is not None:
            mp = {k: _polys_to_frame(map_polys_g.get(k, []), pose_t[i])
                  for k in ("drivable", "divider", "ped_crossing")}
        # the self box IS part of the actor's own input world (it just sits at the
        # origin); it is excluded only from the prediction TARGET.
        U_t[i] = rasterize_bev(bl[near], groups_all[near], cfg.src_range, cfg.src_hw, mp)
        sel = near & (groups_all < N_CLASSES)
        sel[key_row[focal[i]]] = False
        occ_src[i] = torch.from_numpy(_fill_boxes(cfg.src_hw, cfg.src_range, bl[sel]))

    # ---- trajectories tau_j^(i) in actor i's frame at t, with per-step masks ----
    fut_g = np.zeros((N, Tn, 2))                 # global future positions of each focal
    fut_m = np.zeros((N, Tn), np.float32)
    fut_yaw = np.zeros((N, Tn))
    for k, a in enumerate(focal):
        last = pose_t[k, :2]
        for oi, o in enumerate(cfg.traj_offsets):
            b = actor_box_global(frames[o], a) if o in frames else None
            if b is not None:
                last = b[:2]
                fut_yaw[k, oi] = b[2]
                fut_m[k, oi] = 1.0
            fut_g[k, oi] = last
    hist_g = np.zeros((N, Th, 2))
    hist_m = np.zeros((N, Th), np.float32)
    for k, a in enumerate(focal):
        for oi, o in enumerate(cfg.hist_offsets):
            b = actor_box_global(frames[o], a) if o in frames else None
            if b is not None:
                hist_g[k, oi] = b[:2]
                hist_m[k, oi] = 1.0
            else:
                hist_g[k, oi] = pose_t[k, :2]

    def to_frame(pts_g, i):
        x, y, yaw = pose_t[i]
        c, s = np.cos(-yaw), np.sin(-yaw)
        R = np.array([[c, -s], [s, c]])
        return (pts_g.reshape(-1, 2) - np.array([x, y])) @ R.T

    neighbor_traj = np.zeros((N, N, Tn, 2), np.float32)
    for i in range(N):
        neighbor_traj[i] = to_frame(fut_g, i).reshape(N, Tn, 2)
    self_traj = neighbor_traj[np.arange(N), np.arange(N)]
    hist_traj = np.stack([to_frame(hist_g[i], i).reshape(Th, 2) for i in range(N)])
    neighbor_pos = np.stack([to_frame(pose_t[:, :2], i).reshape(N, 2) for i in range(N)])

    # ---- pairwise relation features r_ij (design Sec. 8) ----
    dt_hist = cfg.dt * abs(cfg.hist_offsets[-1]) if Th else cfg.dt
    vel_ego = np.zeros((N, 2))
    ok = hist_m[:, -1] > 0
    vel_ego[ok] = (pose_t[ok, :2] - hist_g[ok, -1]) / dt_hist            # PAST-derived, no leakage
    ego_yaw0 = f0["ego_yaw"]
    c, s = np.cos(-ego_yaw0), np.sin(-ego_yaw0)
    R0 = np.array([[c, -s], [s, c]])
    states = torch.zeros(N, 5)
    states[:, :2] = torch.tensor((pose_t[:, :2] - f0["ego_t"][:2]) @ R0.T, dtype=torch.float32)
    states[:, 2] = torch.tensor(pose_t[:, 2] - ego_yaw0, dtype=torch.float32)
    states[:, 3:5] = torch.tensor(vel_ego @ R0.T, dtype=torch.float32)
    rel_states = states.clone()
    if not cfg.rel_velocity:
        rel_states[:, 3:5] = 0.0
    relation_feats = pairwise_relation_features(rel_states, classes=class_ids).float()

    # ---- targets: future occupancy + dense GT residual flow, per horizon ----
    r0, r1, c0, c1 = cfg.tgt_slice()
    p_tgt = _cell_centres(cfg.tgt_range, cfg.tgt_hw)                     # (Ht,Wt,2) float64
    p_h = torch.cat([p_tgt, torch.ones_like(p_tgt[..., :1])], -1).reshape(-1, 3)

    occ_tgt, flow_gt, flow_m, valid, W_self, unwarp, cond_m = {}, {}, {}, {}, {}, {}, {}
    p_h_np = p_h.numpy()                                                 # (Ht*Wt, 3)
    se2_t = {k: _se2(boxes_all[r][:3]) for k, r in key_row.items()}      # poses at t, once

    # ---- joint-global baseline tensors (actor 0 = ego defines the global frame) ----
    B_glob, Wg, R_a2e = None, {}, None
    if cfg.build_global:
        bl0 = _boxes_to_frame(boxes_all, pose_t[0])
        mp0 = None
        if map_polys_g is not None:
            mp0 = {k: _polys_to_frame(map_polys_g.get(k, []), pose_t[0])
                   for k in ("drivable", "divider", "ped_crossing")}
        B_glob = rasterize_bev(bl0, groups_all, cfg.glob_range, cfg.glob_hw, mp0)
        T0_inv = _se2_inv(se2_t[focal[0]])
        # rotate an ego-frame displacement into actor i's frame
        R_a2e = torch.stack([torch.from_numpy((_se2_inv(se2_t[focal[i]]) @ se2_t[focal[0]])[:2, :2])
                             for i in range(N)]).float()
    for h in cfg.horizons:
        if h not in frames:
            # eval cache: the scene ends before this horizon. Emit empty targets with
            # valid=0 -- every loss and metric is already gated on `valid_{h}`, and the
            # PREDICTION for this horizon is unaffected (it needs no future GT).
            occ_tgt[h] = torch.zeros(N, *cfg.tgt_hw)
            flow_gt[h] = torch.zeros(N, *cfg.tgt_hw, 2)
            flow_m[h] = torch.zeros(N, *cfg.tgt_hw)
            cond_m[h] = torch.zeros(N, *cfg.tgt_hw)
            valid[h] = torch.zeros(N)
            W_self[h] = torch.eye(3, dtype=torch.float64).repeat(N, 1, 1)
            unwarp[h] = torch.zeros(N)
            if cfg.build_global:
                Wg[h] = torch.eye(3, dtype=torch.float64).repeat(N, 1, 1)
            continue
        fh = frames[h]
        bh_all, gh_all, kh_all = _frame_scene(fh)
        kh_row = {k: i for i, k in enumerate(kh_all)}
        se2_h = [_se2(b[:3]) for b in bh_all]                            # poses at t+h, once
        occ_h = torch.zeros(N, *cfg.tgt_hw)
        res_h = torch.zeros(N, *cfg.tgt_hw, 2)
        msk_h = torch.zeros(N, *cfg.tgt_hw)
        cnd_h = torch.zeros(N, *cfg.tgt_hw)
        vld = torch.zeros(N)
        focal_set = set(focal)
        Wm = torch.zeros(N, 3, 3, dtype=torch.float64)
        unw = torch.zeros(N)
        sx0, sx1, sy0, sy1 = cfg.src_range

        for i in range(N):
            if focal[i] not in kh_row:
                Wm[i] = torch.eye(3, dtype=torch.float64)
                continue
            vld[i] = 1.0
            pose_ih = bh_all[kh_row[focal[i]]][:3]
            Ti_t_inv = _se2_inv(se2_t[focal[i]])
            Ti_h = se2_h[kh_row[focal[i]]]
            W = Ti_t_inv @ Ti_h                                          # future frame -> current frame
            Wm[i] = torch.from_numpy(W)

            bl_h = _boxes_to_frame(bh_all, pose_ih)
            sel = (gh_all < N_CLASSES)
            sel[kh_row[focal[i]]] = False                                # self excluded from target
            # only boxes that can touch the target window matter
            near = np.linalg.norm(bl_h[:, :2], axis=1) < (abs(cfg.tgt_range[1]) + 15.0)
            idx_rows = np.where(sel & near)[0]
            occ_h[i] = torch.from_numpy(_fill_boxes(cfg.tgt_hw, cfg.tgt_range, bl_h[idx_rows]))
            # Which target cells belong to an actor the model was actually CONDITIONED
            # on. Only the focal set carries a trajectory, so motion of anything else
            # is irreducible from the model's inputs; reporting on this subset isolates
            # the mechanism from that noise floor (~1/4 of moving target mass).
            cond_rows = [k for k in idx_rows if kh_all[k] in focal_set]
            cnd_h[i] = torch.from_numpy(_fill_boxes(cfg.tgt_hw, cfg.tgt_range, bl_h[cond_rows]))

            imap = (_index_map(bl_h[idx_rows], cfg.tgt_range, cfg.tgt_hw) if len(idx_rows)
                    else np.zeros(cfg.tgt_hw, np.int32))

            # per-instance source transform A_j (W itself for static/unmatched content)
            A = np.empty((len(idx_rows) + 1, 3, 3))
            has_src = np.zeros(len(idx_rows) + 1, bool)
            A[0], has_src[0] = W, True
            for n_, k in enumerate(idx_rows):
                key = kh_all[k]
                if key not in se2_t:
                    A[n_ + 1], has_src[n_ + 1] = W, False                # appeared after t: no source
                    continue
                A[n_ + 1] = Ti_t_inv @ se2_t[key] @ _se2_inv(se2_h[k]) @ Ti_h
                has_src[n_ + 1] = True

            lbl = imap.reshape(-1)
            src_true = np.einsum("nij,nj->ni", A[lbl], p_h_np)[:, :2]
            src_warp = p_h_np @ W.T
            res = (src_warp[:, :2] - src_true).reshape(*cfg.tgt_hw, 2)
            res_h[i] = torch.from_numpy(res).float()
            msk_h[i] = torch.from_numpy(has_src[lbl].reshape(*cfg.tgt_hw)).float()

            # fraction of target occupancy whose true source falls outside the input window
            inside = ((src_true[:, 0] > sx0) & (src_true[:, 0] < sx1) &
                      (src_true[:, 1] > sy0) & (src_true[:, 1] < sy1)).reshape(*cfg.tgt_hw)
            occ_m = (occ_h[i] > 0.5).numpy()
            unw[i] = float((~inside & occ_m).sum()) / max(int(occ_m.sum()), 1)

        occ_tgt[h], flow_gt[h], flow_m[h], cond_m[h] = occ_h, res_h, msk_h, cnd_h
        valid[h], W_self[h], unwarp[h] = vld, Wm, unw
        if cfg.build_global:
            # target cell of actor i at t+h -> its analytic source in the EGO frame
            Wg[h] = torch.stack([
                torch.from_numpy(T0_inv @ se2_h[kh_row[focal[i]]]) if focal[i] in kh_row
                else torch.eye(3, dtype=torch.float64) for i in range(N)])

    return dict(
        n_focal=N, focal=focal, scene_token=scene["scene_token"], token=scene["token"],
        U_t=U_t, occ_src=occ_src,
        occ_tgt=occ_tgt, flow_gt=flow_gt, flow_mask=flow_m, cond_mask=cond_m, valid=valid,
        W_self=W_self, unwarp=unwarp,
        self_traj=torch.tensor(self_traj), self_traj_mask=torch.tensor(fut_m),
        neighbor_traj=torch.tensor(neighbor_traj),
        neighbor_traj_mask=torch.tensor(np.broadcast_to(fut_m[None], (N, N, Tn)).copy()),
        neighbor_pos=torch.tensor(neighbor_pos, dtype=torch.float32),
        hist_traj=torch.tensor(hist_traj, dtype=torch.float32),
        hist_mask=torch.tensor(hist_m),
        relation_feats=relation_feats, class_ids=class_ids, role_ids=role_ids,
        states=states, size_lw=size_lw, fut_global=torch.tensor(fut_g, dtype=torch.float32),
        pose_t=torch.tensor(pose_t, dtype=torch.float32),
        B_glob=B_glob, Wg=Wg, R_a2e=R_a2e,
    )
