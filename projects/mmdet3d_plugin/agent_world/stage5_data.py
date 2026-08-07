"""Stage-5 dataset: the oracle's GT supervision joined with the FROZEN VAD's world.

Per keyframe (joined on the nuScenes sample token):

  inputs  U_t        <- crops of VAD's learned BEV at the focal actors' poses
                        (design Stage 5: the WM consumes the planner's own world)
          occ_src    <- raster of VAD's DETECTED boxes in each focal frame --
                        the analytic-warp baseline stays deployment-honest
          traj cond  <- GT during training (Stage-3 finding F2: train clean);
                        VAD's matched multi-mode forecasts at deployment eval
  targets            <- unchanged GT rasters (future occupancy + analytic flow),
                        built by the same oracle machinery, in a window that fits
                        VAD's 30 x 60 m support

Frame chain: oracle poses are GLOBAL; VAD's BEV lives in the LIDAR frame
(pc_range x in [-15, 15] lateral, y in [-30, 30] longitudinal). Each focal pose
is taken global -> ego(t) -> lidar(t) with the pkl's lidar2ego calibration, and
the crop is a `crop_warp_local_bev` affine on the (C, 100, 100) feature grid --
the path validated against direct rasterization in `tests/test_oracle_v2.py`.
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import os
import pickle
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from agent_world.geometry import crop_warp_local_bev
from agent_world.oracle_dataset_v2 import SceneCfg, _se2, _se2_inv, build_scene_tensors_v2
from agent_world.rasterizer_v2 import _fill_boxes
from agent_world.train_v6 import SceneDataset

# VAD-tiny world (LIDAR frame): x lateral +-15, y longitudinal +-30, (100, 100) cells
VAD_RANGE = (-15.0, 15.0, -30.0, 30.0)
VAD_HW = (100, 100)
# nuScenes 10-class id -> our 3-class group (car..cone); -1 = not a traffic agent
VAD_LBL_TO_GROUP = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: -1, 6: 2, 7: 2, 8: 1, 9: -1}


def stage5_cfg(**kw) -> SceneCfg:
    """Windows that fit inside VAD's 30 x 60 m support (0.5 m cells kept)."""
    return SceneCfg(
        src_range=(-15.75, 15.75, -7.75, 7.75), src_hw=(32, 64),     # 32 x 16 m input
        tgt_range=(-11.75, 11.75, -5.75, 5.75), tgt_hw=(24, 48),     # 24 x 12 m target
        **kw)


def stage5_cfg_fwd(**kw) -> SceneCfg:
    """FORWARD-SHIFTED window -- what a planner actually needs to see.

    The symmetric window above reaches 11.75 m ahead, but a nuScenes ego covers a
    median 16.6 m (p90 29.3 m) in the benchmark's 3 s horizon: only 35.7% of plans
    END inside it, so a candidate's late footprint -- where essentially all of the
    metric's collisions live -- falls outside the predicted world and NO cost
    model, not even the GT-future ceiling, can rank candidates (measured: rank AUC
    0.64 for the GT cost, ~0.49 for the WM, i.e. chance).

    Shifting the same canonical crop forward to 23.75 m raises that to 74.7% while
    staying inside VAD's support: the ego's heading maps to the LIDAR +y axis
    (+-30 m), and 23.75 m ahead of the box centre is 25.15 m from the LIDAR origin;
    the 27.75 m input reach is 29.15 m, just inside. The window stays canonical and
    shared -- "ahead of me" in every actor's own frame -- so the design's shared
    transition is unchanged; only where each actor looks moves.
    """
    return SceneCfg(
        src_range=(-11.75, 27.75, -9.75, 9.75), src_hw=(40, 80),     # 40 x 20 m input
        tgt_range=(-7.75, 23.75, -5.75, 5.75), tgt_hw=(24, 64),      # 32 x 12 m target
        **kw)


WINDOWS = {"small": stage5_cfg, "fwd": stage5_cfg_fwd}


def quaternion_yaw(q) -> float:
    from pyquaternion import Quaternion
    v = Quaternion(q).rotate(np.array([1.0, 0.0, 0.0]))
    return float(np.arctan2(v[1], v[0]))


class Stage5Dataset(SceneDataset):
    """Oracle supervision + VAD world. ``vad_dir`` holds extract_vad_feats npz."""

    def __init__(self, oracle_path, vad_dir, vad_pkl, cfg: SceneCfg, limit: int = -1,
                 min_support: float = 0.5, future_feats: bool = False):
        """``future_feats``: additionally crop the FUTURE keyframes' VAD features at
        the focal actors' future poses -- the x1 targets for feature-space flow
        matching (FlowWM-style). Future tokens come from the pkl's `next` chain."""
        super().__init__(oracle_path, cfg, limit)
        self.vad_dir = vad_dir
        self.min_support = min_support
        self.future_feats = future_feats
        infos = pickle.load(open(vad_pkl, "rb"))["infos"]
        self.calib = {i["token"]: dict(
            l2e_t=np.array(i["lidar2ego_translation"], np.float64),
            l2e_yaw=quaternion_yaw(i["lidar2ego_rotation"])) for i in infos}
        self.next_tok = {i["token"]: i.get("next", "") for i in infos}
        # keep only keyframes with a dumped, LOADABLE VAD npz (a *_bad.npy manifest
        # next to the cache dir lists corrupt files found by the parallel scan)
        self.have = {f[:-4] for f in os.listdir(vad_dir) if f.endswith(".npz")}
        bad_path = vad_dir.rstrip("/") + "_bad.npy"
        if os.path.exists(bad_path):
            self.have -= set(np.load(bad_path).tolist())
        keep = [k for k, s in enumerate(self.scenes) if s["token"] in self.have]
        self.scenes = [self.scenes[k] for k in keep]
        self.scene_ids = [self.scene_ids[k] for k in keep]

    def token_at(self, token: str, offset: int):
        """Sample token ``offset`` keyframes ahead via the pkl chain (None if broken)."""
        t = token
        for _ in range(offset):
            t = self.next_tok.get(t, "")
            if not t:
                return None
        return t if t in self.have else None

    def pose_to_lidar(self, scene, pose_g):
        """Global SE(2) poses (N, 3) -> the keyframe's LIDAR frame (approx. z-planar)."""
        f0 = scene["frames"][0]
        cal = self.calib[scene["token"]]
        T_ge = _se2((f0["ego_t"][0], f0["ego_t"][1], f0["ego_yaw"]))
        T_el = _se2((cal["l2e_t"][0], cal["l2e_t"][1], cal["l2e_yaw"]))
        T = _se2_inv(T_el) @ _se2_inv(T_ge)
        out = np.empty_like(pose_g)
        xy1 = np.c_[pose_g[:, :2], np.ones(len(pose_g))]
        out[:, :2] = (xy1 @ T.T)[:, :2]
        out[:, 2] = pose_g[:, 2] - f0["ego_yaw"] - cal["l2e_yaw"]
        return out

    def __getitem__(self, i):
        out = super().__getitem__(i)
        scene = self.scenes[i]
        cfg = self.cfg
        z = np.load(os.path.join(self.vad_dir, scene["token"] + ".npz"))

        d_pose = None
        # focal poses (global) came through the parent as pose_t? parent doesn't
        # return it in `out`; recompute cheaply from the oracle scene record.
        from agent_world.oracle_dataset_v2 import actor_box_global
        focal = scene["focal_inst"]
        pose_g = np.stack([actor_box_global(scene["frames"][0], a)[:3] for a in focal])
        pose_l = self.pose_to_lidar(scene, pose_g)                    # (A, 3) lidar frame

        # ---- VAD BEV crops replace the GT-raster input ----
        bev = torch.from_numpy(np.ascontiguousarray(z["bev"])).float()  # (100, 100, C)
        bev = bev.permute(2, 0, 1)                                      # (C, Hy, Wx)
        # our geometry convention: W spans x, H spans y -> (C, H=y, W=x). VAD grid
        # rows index y (long.), cols index x (lat.) already.
        poses_t = torch.tensor(pose_l, dtype=torch.float32)
        U = crop_warp_local_bev(bev.unsqueeze(0), poses_t, VAD_RANGE,
                                cfg.src_range, cfg.src_hw)              # (A, C, h, w)
        # support mask: fraction of the crop that falls inside VAD's window
        ones = torch.ones(1, 1, *VAD_HW)
        sup = crop_warp_local_bev(ones, poses_t, VAD_RANGE, cfg.src_range, cfg.src_hw)
        support = sup[:, 0].mean(dim=(-2, -1))                          # (A,)

        # ---- detected occupancy as the deployment-honest warp source ----
        det_xy = z["boxes"][:, :2]
        # mmdet3d-0.17 lidar boxes store yaw as (-geometric - pi/2); undo it
        # (convention confirmed against vad_nuscenes_converter.py line 345)
        det_yaw = -z["boxes"][:, 6] - np.pi / 2 if z["boxes"].shape[1] > 6 \
            else np.zeros(len(det_xy))
        det_wl = z["boxes"][:, 3:5]                                     # w, l (lidar box conv)
        det_grp = np.array([VAD_LBL_TO_GROUP.get(int(l), -1) for l in z["labels"]])
        keep = det_grp >= 0
        occ_det = torch.zeros(len(focal), *cfg.src_hw)
        for a in range(len(focal)):
            T_al = _se2_inv(_se2(pose_l[a]))
            xy1 = np.c_[det_xy[keep], np.ones(keep.sum())]
            loc = (xy1 @ T_al.T)[:, :2]
            yaw = det_yaw[keep] - pose_l[a, 2]
            bl = np.c_[loc, yaw, det_wl[keep][:, 1], det_wl[keep][:, 0]]
            # drop the detection that IS the focal actor (self excluded, as in the oracle)
            not_self = np.linalg.norm(loc, axis=1) > 1.5
            occ_det[a] = torch.from_numpy(
                _fill_boxes(cfg.src_hw, cfg.src_range, bl[not_self]))
        out["U_t"] = U.half()
        out["occ_src_det"] = occ_det.half()
        out["support"] = support
        out["det_count"] = torch.tensor(float(keep.sum())).expand(len(focal)).clone()

        if self.future_feats:
            # x1 targets: FUTURE keyframes' frozen VAD features cropped at each
            # focal actor's FUTURE pose, in that keyframe's lidar frame.
            A = len(focal)
            for h in cfg.horizons:
                fut = torch.zeros(A, U.shape[1], *cfg.src_hw, dtype=torch.half)
                fval = torch.zeros(A)
                tok_h = self.token_at(scene["token"], h)
                fr_h = scene["frames"].get(h)
                if tok_h is not None and fr_h is not None and tok_h in self.calib:
                    zf = np.load(os.path.join(self.vad_dir, tok_h + ".npz"))
                    bev_f = torch.from_numpy(np.ascontiguousarray(zf["bev"])).float()
                    bev_f = bev_f.permute(2, 0, 1)
                    cal = self.calib[tok_h]
                    T_ge = _se2((fr_h["ego_t"][0], fr_h["ego_t"][1], fr_h["ego_yaw"]))
                    T_el = _se2((cal["l2e_t"][0], cal["l2e_t"][1], cal["l2e_yaw"]))
                    T = _se2_inv(T_el) @ _se2_inv(T_ge)
                    poses_f, ok = [], []
                    for a in focal:
                        b = actor_box_global(fr_h, a)
                        if b is None:
                            poses_f.append([0.0, 0.0, 0.0]); ok.append(0.0)
                        else:
                            xy = (T @ np.array([b[0], b[1], 1.0]))[:2]
                            poses_f.append([xy[0], xy[1],
                                            b[2] - fr_h["ego_yaw"] - cal["l2e_yaw"]])
                            ok.append(1.0)
                    poses_f = torch.tensor(poses_f, dtype=torch.float32)
                    crop = crop_warp_local_bev(bev_f.unsqueeze(0), poses_f, VAD_RANGE,
                                               cfg.src_range, cfg.src_hw)
                    fut = crop.half()
                    fval = torch.tensor(ok)
                out[f"fut_feat_{h}"] = fut
                out[f"fut_feat_valid_{h}"] = fval
        return out
