"""Turn cached oracle scenes (:mod:`.oracle_builder`) into world-model tensors.

For each scene we build, entirely from the real annotations:
  * B_t^ego            : full current scene rasterized in ego(t) frame
  * U_{i,t}            : per-focal canonical local crop of B_t
  * B*_{t+h}           : full FUTURE scene (all actors + static map) in ego(t+h)
  * U*_{i,t+h}         : crop of B*_{t+h} into the focal's FUTURE frame i(t+h)
                         (design 10.2 -- target uses future ego frame & future pose)
  * self_traj          : focal's real future positions in its current frame i(t)
  * relation_feats     : pairwise relations among focal actors at t
  * valid masks        : focal actor present at t+h (matched by instance token)

Batching = one scene (its N focal actors), matching the cross-actor interaction
design. Also returns the global BEV tensors for the joint-global WM baseline.
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

from agent_world.rasterizer import rasterize_bev, N_CHANNELS
from agent_world.geometry import (
    crop_warp_local_bev, ego_to_agent_matrix, transform_points, pairwise_relation_features,
)


@dataclass
class BevCfg:
    bev_range: tuple = (-50.0, 50.0, -50.0, 50.0)
    bev_hw: tuple = (200, 200)
    local_range: tuple = (-30.0, 30.0, -10.0, 10.0)
    local_hw: tuple = (40, 120)
    horizon_offsets: List[int] = field(default_factory=lambda: [2, 4, 6])
    traj_offsets: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    use_map: bool = True


def _to_frame_boxes(boxes_g, ego_t, ego_yaw):
    """Global boxes (M,5)[x,y,yaw,l,w] -> target ego frame."""
    if len(boxes_g) == 0:
        return boxes_g.copy()
    c, s = np.cos(-ego_yaw), np.sin(-ego_yaw)
    R = np.array([[c, -s], [s, c]], np.float32)
    out = boxes_g.copy()
    out[:, :2] = (boxes_g[:, :2] - ego_t[:2].astype(np.float32)) @ R.T
    out[:, 2] = boxes_g[:, 2] - ego_yaw
    return out


def _to_frame_polys(polys, ego_t, ego_yaw):
    c, s = np.cos(-ego_yaw), np.sin(-ego_yaw)
    R = np.array([[c, -s], [s, c]], np.float32)
    out = []
    for p in polys:
        out.append((p[:, :2] - ego_t[:2].astype(np.float32)) @ R.T)
    return out


def _map_in_frame(map_polys, ego_t, ego_yaw, use_map):
    if not use_map or map_polys is None:
        return None
    return {k: _to_frame_polys(map_polys.get(k, []), ego_t, ego_yaw)
            for k in ("drivable", "divider", "ped_crossing")}


def _inst_pose_in_frame(frame, inst_tok, ego_t, ego_yaw):
    """Find instance in a frame; return (x,y,yaw) in that ego frame or None."""
    if inst_tok not in frame['inst']:
        return None
    j = frame['inst'].index(inst_tok)
    b = _to_frame_boxes(frame['boxes'][j:j + 1], ego_t, ego_yaw)[0]
    return b[:3]


def build_scene_tensors(scene, cfg: BevCfg):
    frames = scene['frames']
    f0 = frames[0]
    et0, ey0 = f0['ego_t'], f0['ego_yaw']
    focal_inst = scene['focal_inst']
    N = len(focal_inst)

    # ---- current global BEV in ego(t) ----
    boxes0 = _to_frame_boxes(f0['boxes'], et0, ey0)
    map0 = _map_in_frame(scene['map_polys'], et0, ey0, cfg.use_map)
    B_t = rasterize_bev(boxes0, f0['groups'], cfg.bev_range, cfg.bev_hw, map0)  # (C,H,W)

    # focal current poses / classes / states (velocity via finite diff to t+1)
    idx0 = {inst: i for i, inst in enumerate(f0['inst'])}
    focal_i = [idx0[t] for t in focal_inst]
    focal_pose_t = torch.tensor(boxes0[focal_i, :3], dtype=torch.float32)         # (N,3)
    class_ids = torch.tensor(f0['groups'][focal_i], dtype=torch.long)
    # velocity from frame 0->1 (0.5 s) in ego(t)
    f1 = frames[1]
    vel = np.zeros((N, 2), np.float32)
    for k, inst in enumerate(focal_inst):
        p1 = _inst_pose_in_frame(f1, inst, et0, ey0)  # next pose in SAME ego(t) frame
        if p1 is not None:
            vel[k] = (p1[:2] - focal_pose_t[k, :2].numpy()) / 0.5
    states = torch.zeros(N, 5)
    states[:, :3] = focal_pose_t
    states[:, 3:5] = torch.tensor(vel)
    # Oracle: convey future motion ONLY through the GT trajectories, so the
    # relation features carry static geometry (rel. position/heading/dist/class)
    # with velocity zeroed -- otherwise rel. velocity is a constant-velocity
    # shortcut that lets the model bypass the trajectory conditioning (which would
    # defeat the trajectory-shuffle / removal diagnostics, design 19.1-19.2).
    rel_states = states.clone()
    rel_states[:, 3:5] = 0.0
    relation_feats = pairwise_relation_features(rel_states, classes=class_ids).float()

    # ---- current local crops U_{i,t} ----
    U_t = crop_warp_local_bev(B_t.unsqueeze(0), focal_pose_t, cfg.bev_range,
                              cfg.local_range, cfg.local_hw)                      # (N,C,Hl,Wl)

    # ---- each focal's future positions in ego(t) frame ----
    T = len(cfg.traj_offsets)
    c0, s0 = np.cos(-ey0), np.sin(-ey0)
    R0 = np.array([[c0, -s0], [s0, c0]], np.float32)
    fut_ego = torch.zeros(N, T, 2)
    for k, inst in enumerate(focal_inst):
        last = focal_pose_t[k, :2].numpy()
        for oi, o in enumerate(cfg.traj_offsets):
            fr = frames[o]
            if inst in fr['inst']:
                g = fr['boxes'][fr['inst'].index(inst), :2]
                last = (g - et0[:2].astype(np.float32)) @ R0.T
            fut_ego[k, oi] = torch.tensor(last)      # hold last known if absent

    # ---- trajectory of every actor j in every focal i's frame: tau_j^(i) ----
    neighbor_traj = torch.zeros(N, N, T, 2)
    for i in range(N):
        T_e2a = ego_to_agent_matrix(focal_pose_t[i, 0], focal_pose_t[i, 1], focal_pose_t[i, 2]).float()
        neighbor_traj[i] = transform_points(T_e2a, fut_ego)          # (N,T,2)
    self_traj = neighbor_traj[torch.arange(N), torch.arange(N)]      # (N,T,2) diagonal

    # ---- future targets: full future scene cropped into focal FUTURE frame ----
    U_future, valid, B_future, focal_pose_future = {}, {}, {}, {}
    for o in cfg.horizon_offsets:
        fr = frames[o]
        et, ey = fr['ego_t'], fr['ego_yaw']
        boxes = _to_frame_boxes(fr['boxes'], et, ey)
        mp = _map_in_frame(scene['map_polys'], et, ey, cfg.use_map)
        Bf = rasterize_bev(boxes, fr['groups'], cfg.bev_range, cfg.bev_hw, mp)     # (C,H,W)
        B_future[o] = Bf
        poses, vmask = [], []
        for inst in focal_inst:
            p = _inst_pose_in_frame(fr, inst, et, ey)
            if p is None:
                poses.append([0.0, 0.0, 0.0]); vmask.append(0.0)
            else:
                poses.append(list(p)); vmask.append(1.0)
        poses = torch.tensor(poses, dtype=torch.float32)
        focal_pose_future[o] = poses
        valid[o] = torch.tensor(vmask)
        U_future[o] = crop_warp_local_bev(Bf.unsqueeze(0), poses, cfg.bev_range,
                                          cfg.local_range, cfg.local_hw)
    return dict(
        U_t=U_t, U_future=U_future, valid=valid, self_traj=self_traj,
        neighbor_traj=neighbor_traj, fut_ego=fut_ego,
        relation_feats=relation_feats, class_ids=class_ids, states=states,
        focal_pose_t=focal_pose_t, focal_pose_future=focal_pose_future,
        B_t=B_t, B_future=B_future, n_focal=N,
    )
