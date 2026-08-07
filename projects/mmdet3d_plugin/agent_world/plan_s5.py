"""Stage-5 selection planner: the last feasibility gate (design criterion 29.4).

Everything upstream of this script established that (a) the agent-centric WM keeps
its conditioning value on learned VAD features (F5), (b) refinement is a dead end
but candidate SCORING survives full deployment conditioning (Stage 4), and (c) the
deployment occupancy must come from the DIRECT-DECODE head, not warping the sparse
detection raster (s5b_det verdict).  This script closes the loop on the standard
nuScenes open-loop benchmark:

  candidates  = VAD-base's own 3-command ego plans  +  a kinematic fan
  cost        = predicted occupancy under the swept ego footprint, direct-decoded
                from the s5b WM at 1 s and 2 s, with per-candidate REACTIVE
                conditioning (the candidate is the ego's plan in imagination)
  conditioning= fully deployment-honest -- VAD detections as the actor set, VAD's
                multi-mode forecasts as their plans, ego odometry for history
  policies    = vad          : VAD-base plan for the GT command (baseline)
                {wm,static,gt}_veto : keep the VAD plan unless its predicted cost
                    exceeds tau; then the admissible candidate closest to the VAD
                    plan (minimum-deviation evasive action)
                {wm,static,gt}_argmin : pure min-cost (progress tie-break) --
                    a diagnostic, expected to trade L2 for collisions
  metric      = the repo's own ST-P3 PlanningMetric (the implementation that
                reproduced LAW 0.240/0.491/0.839 and the VAD baselines), averaged
                over fut_valid_flag samples exactly like the upstream evaluator.

``static`` scores the same candidates by analytically warping the CURRENT
detection raster (frozen world, no WM) -- the control that isolates what the
world model adds.  ``gt`` scores with the real future annotations (ceiling).

Run (validate plumbing on a small slice first)::

    python projects/mmdet3d_plugin/agent_world/plan_s5.py \
        --ckpt work_dirs/agentwm/stage5/s5b_full/ckpt.pth --limit 200

Calibrate tau on the train split (``--pkl ..._train.pkl --vad-dir ..._train``),
then run the full val with the chosen tau highlighted.
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import copy
import json
import os
import pickle
import time

import cv2
import numpy as np
import torch
from skimage.draw import polygon
from torch.utils.data import DataLoader, Dataset

from agent_world.geometry import crop_warp_local_bev, pairwise_relation_features
from agent_world.openloop_v6 import (ACCELS, YAWRATES, EGO_L, EGO_W, MARGIN,
                                     candidate_fan, ego_forward, se2_batch)
from agent_world.oracle_dataset_v2 import SceneCfg, _boxes_to_frame, _cell_centres, _se2, _se2_inv
from agent_world.rasterizer_v2 import N_CLASSES, _fill_boxes
from agent_world.relevance import relevance_score
from agent_world.stage5_data import (VAD_HW, VAD_LBL_TO_GROUP, VAD_RANGE, WINDOWS,
                                     quaternion_yaw)
from agent_world.train_v6 import WMSystem
from agent_world.world_model_v3 import analytic_source, sample_field, warp_occupancy

EGO_BOX_DX = 1.40                      # ego box centre sits 1.40 m ahead of the ego origin
FOCAL_RADIUS, MAX_SURROUNDING = 40.0, 8   # mirror oracle_builder_v2's actor selection
N_PLAN, DT = 6, 0.5                    # nuScenes planning: 6 steps of 0.5 s
# The cost must protect exactly the footprint the METRIC scores, or a collision
# delta is partly a footprint definition. ST-P3 sweeps a 4.084 x 1.85 m box placed
# +0.5 m ahead of the trajectory point (which is the ego ORIGIN); our target grid
# is centred on the ego BOX CENTRE, a further 1.40 m forward.
STP3_H, STP3_W, STP3_DX = 4.084, 1.85, 0.5
# The GT set the metric scores is what the TEST PIPELINE leaves behind, not the raw
# annotations: CustomObjectRangeFilter then CustomObjectNameFilter (VAD_base_e2e.py
# :338-339). They remove 52% of valid_flag boxes, so skipping them inflates every
# collision number -- including the VAD baseline that everything is compared to.
VAD_CLASSES = frozenset(("car", "truck", "construction_vehicle", "bus", "trailer",
                         "barrier", "motorcycle", "bicycle", "pedestrian",
                         "traffic_cone"))
PC_BEV = (-15.0, -30.0, 15.0, 30.0)                       # x0, y0, x1, y1 (box centres)
# vocabulary around the imitation prior; (1.0, 0.0) IS the prior and must come first
SPEED_SCALES = [1.0, 0.85, 0.7, 0.5, 0.3, 0.0, 1.15]
LAT_OFFSETS = [0.0, -0.75, 0.75, -1.5, 1.5]
# Score at 1 s / 2 s / 4 s. The 4 s point sits beyond the 3 s plan (candidates are
# extrapolated constant-velocity there) but without it the cost is blind to the
# late collisions that dominate the 3 s metric -- the smoke run showed veto
# fallbacks that were admissible at 1-2 s and hit something at 3 s.
COST_HORIZONS = [2, 4, 8]


# ---------------------------------------------------------------------------
# ST-P3 planning metric -- verbatim copy of the collision/L2 machinery from
# projects/mmdet3d_plugin/VAD/planner/metric_stp3.py (the implementation that all
# baseline numbers in this project were produced with), minus the mmdet-stack
# imports so it runs in the oracle conda env.
# ---------------------------------------------------------------------------
ego_width, ego_length = 1.85, 4.084


class PlanningMetric:
    def __init__(self):
        self.X_BOUND = [-50.0, 50.0, 0.5]
        self.Y_BOUND = [-50.0, 50.0, 0.5]
        self.Z_BOUND = [-10.0, 10.0, 20.0]
        dx, bx, _ = self.gen_dx_bx(self.X_BOUND, self.Y_BOUND, self.Z_BOUND)
        self.dx, self.bx = dx[:2], bx[:2]
        bev_resolution, bev_start_position, bev_dimension = \
            self.calculate_birds_eye_view_parameters(self.X_BOUND, self.Y_BOUND, self.Z_BOUND)
        self.bev_resolution = bev_resolution.numpy()
        self.bev_start_position = bev_start_position.numpy()
        self.bev_dimension = bev_dimension.numpy()
        self.W = ego_width
        self.H = ego_length
        self.category_index = {'human': [2, 3, 4, 5, 6, 7, 8],
                               'vehicle': [14, 15, 16, 17, 18, 19, 20, 21, 22, 23]}

    def gen_dx_bx(self, xbound, ybound, zbound):
        dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
        bx = torch.Tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]])
        nx = torch.LongTensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]])
        return dx, bx, nx

    def calculate_birds_eye_view_parameters(self, x_bounds, y_bounds, z_bounds):
        bev_resolution = torch.tensor([row[2] for row in [x_bounds, y_bounds, z_bounds]])
        bev_start_position = torch.tensor([row[0] + row[2] / 2.0
                                           for row in [x_bounds, y_bounds, z_bounds]])
        bev_dimension = torch.tensor([(row[1] - row[0]) / row[2]
                                      for row in [x_bounds, y_bounds, z_bounds]], dtype=torch.long)
        return bev_resolution, bev_start_position, bev_dimension

    def get_label(self, gt_agent_boxes, gt_agent_feats):
        segmentation_np, pedestrian_np = self.get_birds_eye_view_label(gt_agent_boxes,
                                                                       gt_agent_feats)
        segmentation = torch.from_numpy(segmentation_np).long().unsqueeze(0)
        pedestrian = torch.from_numpy(pedestrian_np).long().unsqueeze(0)
        return segmentation, pedestrian

    def get_birds_eye_view_label(self, gt_agent_boxes, gt_agent_feats):
        T = 6
        segmentation = np.zeros((T, self.bev_dimension[0], self.bev_dimension[1]))
        pedestrian = np.zeros((T, self.bev_dimension[0], self.bev_dimension[1]))
        agent_num = gt_agent_feats.shape[1]
        gt_agent_boxes = gt_agent_boxes.tensor.cpu().numpy()
        gt_agent_feats = gt_agent_feats.cpu().numpy()
        gt_agent_fut_trajs = gt_agent_feats[..., :T * 2].reshape(-1, 6, 2)
        gt_agent_fut_mask = gt_agent_feats[..., T * 2:T * 3].reshape(-1, 6)
        gt_agent_fut_yaw = gt_agent_feats[..., T * 3 + 10:T * 4 + 10].reshape(-1, 6, 1)
        gt_agent_fut_trajs = np.cumsum(gt_agent_fut_trajs, axis=1)
        gt_agent_fut_yaw = np.cumsum(gt_agent_fut_yaw, axis=1)
        gt_agent_boxes[:, 6:7] = -1 * (gt_agent_boxes[:, 6:7] + np.pi / 2)
        gt_agent_fut_trajs = gt_agent_fut_trajs + gt_agent_boxes[:, np.newaxis, 0:2]
        gt_agent_fut_yaw = gt_agent_fut_yaw + gt_agent_boxes[:, np.newaxis, 6:7]
        for t in range(T):
            for i in range(agent_num):
                if gt_agent_fut_mask[i][t] == 1:
                    category_index = int(gt_agent_feats[0, i][27])
                    agent_length, agent_width = gt_agent_boxes[i][4], gt_agent_boxes[i][3]
                    x_a = gt_agent_fut_trajs[i, t, 0]
                    y_a = gt_agent_fut_trajs[i, t, 1]
                    yaw_a = gt_agent_fut_yaw[i, t, 0]
                    param = [x_a, y_a, yaw_a, agent_length, agent_width]
                    if category_index in self.category_index['vehicle']:
                        poly_region = self._get_poly_region_in_image(param)
                        cv2.fillPoly(segmentation[t], [poly_region], 1.0)
                    if category_index in self.category_index['human']:
                        poly_region = self._get_poly_region_in_image(param)
                        cv2.fillPoly(pedestrian[t], [poly_region], 1.0)
        return segmentation, pedestrian

    def _get_poly_region_in_image(self, param):
        lidar2cv_rot = np.array([[1, 0], [0, -1]])
        x_a, y_a, yaw_a, agent_length, agent_width = param
        trans_a = np.array([[x_a, y_a]]).T
        rot_mat_a = np.array([[np.cos(yaw_a), -np.sin(yaw_a)],
                              [np.sin(yaw_a), np.cos(yaw_a)]])
        agent_corner = np.array([
            [agent_length / 2, -agent_length / 2, -agent_length / 2, agent_length / 2],
            [agent_width / 2, agent_width / 2, -agent_width / 2, -agent_width / 2]])
        agent_corner_lidar = np.matmul(rot_mat_a, agent_corner) + trans_a
        agent_corner_cv2 = (np.matmul(lidar2cv_rot, agent_corner_lidar)
                            - self.bev_start_position[:2, None]
                            + self.bev_resolution[:2, None] / 2.0).T / self.bev_resolution[:2]
        return np.round(agent_corner_cv2).astype(np.int32)

    def evaluate_single_coll(self, traj, segmentation):
        pts = np.array([
            [-self.H / 2. + 0.5, self.W / 2.],
            [self.H / 2. + 0.5, self.W / 2.],
            [self.H / 2. + 0.5, -self.W / 2.],
            [-self.H / 2. + 0.5, -self.W / 2.],
        ])
        pts = (pts - self.bx.cpu().numpy()) / (self.dx.cpu().numpy())
        pts[:, [0, 1]] = pts[:, [1, 0]]
        rr, cc = polygon(pts[:, 1], pts[:, 0])
        rc = np.concatenate([rr[:, None], cc[:, None]], axis=-1)
        n_future, _ = traj.shape
        trajs = traj.view(n_future, 1, 2)
        trajs_ = copy.deepcopy(trajs)
        trajs_[:, :, [0, 1]] = trajs_[:, :, [1, 0]]
        trajs_ = trajs_ / self.dx.to(trajs.device)
        trajs_ = trajs_.cpu().numpy() + rc
        r = (self.bev_dimension[0] - trajs_[:, :, 0]).astype(np.int32)
        r = np.clip(r, 0, self.bev_dimension[0] - 1)
        c = trajs_[:, :, 1].astype(np.int32)
        c = np.clip(c, 0, self.bev_dimension[1] - 1)
        collision = np.full(n_future, False)
        for t in range(n_future):
            rr, cc = r[t], c[t]
            I = np.logical_and(np.logical_and(rr >= 0, rr < self.bev_dimension[0]),
                               np.logical_and(cc >= 0, cc < self.bev_dimension[1]))
            collision[t] = np.any(segmentation[t, rr[I], cc[I]].cpu().numpy())
        return torch.from_numpy(collision).to(device=traj.device)

    def evaluate_coll(self, trajs, gt_trajs, segmentation):
        B, n_future, _ = trajs.shape
        obj_coll_sum = torch.zeros(n_future, device=segmentation.device)
        obj_box_coll_sum = torch.zeros(n_future, device=segmentation.device)
        for i in range(B):
            gt_box_coll = self.evaluate_single_coll(gt_trajs[i], segmentation[i])
            xx, yy = trajs[i, :, 0], trajs[i, :, 1]
            xi = ((-self.bx[0] / 2 - yy) / self.dx[0]).long()
            yi = ((-self.bx[1] / 2 + xx) / self.dx[1]).long()
            m1 = torch.logical_and(
                torch.logical_and(xi >= 0, xi < self.bev_dimension[0]),
                torch.logical_and(yi >= 0, yi < self.bev_dimension[1])).to(gt_box_coll.device)
            m1 = torch.logical_and(m1, torch.logical_not(gt_box_coll))
            ti = torch.arange(n_future)
            obj_coll_sum[ti[m1]] += segmentation[i, ti[m1], xi[m1], yi[m1]].long()
            m2 = torch.logical_not(gt_box_coll)
            box_coll = self.evaluate_single_coll(trajs[i], segmentation[i]).to(ti.device)
            obj_box_coll_sum[ti[m2]] += box_coll[ti[m2]].long()
        return obj_coll_sum, obj_box_coll_sum

    def compute_L2(self, trajs, gt_trajs):
        pred_len = trajs.shape[0]
        return float(sum(torch.sqrt((trajs[i, 0] - gt_trajs[i, 0]) ** 2
                                    + (trajs[i, 1] - gt_trajs[i, 1]) ** 2)
                         for i in range(pred_len)) / pred_len)


class _Boxes:
    """Duck-typed stand-in for LiDARInstance3DBoxes (the metric only reads .tensor)."""
    def __init__(self, t):
        self.tensor = t


def stp3_metrics(pm, traj_pos, gt_pos, occupancy):
    """L2 / collision at 1/2/3 s for ONE plan, same slicing as compute_planner_metric_stp3."""
    out = {}
    for i in range(3):
        cur = (i + 1) * 2
        out[f"L2_{i+1}s"] = pm.compute_L2(traj_pos[:cur], gt_pos[:cur])
        obj, box = pm.evaluate_coll(traj_pos[None, :cur], gt_pos[None, :cur], occupancy)
        out[f"obj_col_{i+1}s"] = float(obj.mean())
        out[f"box_col_{i+1}s"] = float(box.mean())
    return out


# ---------------------------------------------------------------------------
# deployment-honest sample assembly
# ---------------------------------------------------------------------------

def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def plan_to_pose(pos, Tn, gate=0.15):
    """(N_PLAN, 2) ego-origin positions -> (Tn, 3) poses, constant-velocity extended.

    Heading is finite-differenced from the path and held through near-stationary
    steps; 0 is the correct initial heading because these poses are expressed in
    the ego's OWN frame at t.
    """
    step = pos[-1] - pos[-2]
    ext = pos[-1] + np.outer(np.arange(1, Tn - len(pos) + 1), step)
    p = np.concatenate([pos, ext])[:Tn]
    d = np.diff(np.concatenate([np.zeros((1, 2)), p]), axis=0)
    yaw, prev = np.zeros(Tn), 0.0
    for t in range(Tn):
        if np.linalg.norm(d[t]) > gate:
            prev = np.arctan2(d[t, 1], d[t, 0])
        yaw[t] = prev
    return np.concatenate([p, yaw[:, None]], -1)


def anchored_variants(pos, scales, lats, Tn, ramp_steps=2):
    """Perturbations AROUND the imitation prior: speed scalings x lateral offsets.

    A pure kinematic fan is a terrible fallback -- on val its candidates sit ~8.5 m
    from the GT plan, so any veto that fires wrecks L2 even when the veto was right.
    Real selection planners score a vocabulary built around the prior, so that
    "avoid this" can mean "same plan, a bit slower / a metre to the left" instead of
    "abandon the route". Speed is rescaled along the prior's own arc length (0 = an
    emergency stop) and the lateral offset ramps in over ``ramp_steps`` so the
    variant starts where the ego actually is.
    """
    p0 = np.concatenate([np.zeros((1, 2)), pos])                      # include origin
    seg = np.linalg.norm(np.diff(p0, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])                       # arc length
    tail = (p0[-1] - p0[-2]) / max(seg[-1], 1e-6)                     # unit heading at the end
    out = []
    for a in scales:
        q = np.empty_like(pos)
        for t in range(len(pos)):
            st = s[t + 1] * a
            if st <= s[-1]:
                j = int(np.searchsorted(s, st, "right") - 1)
                j = min(max(j, 0), len(s) - 2)
                w = (st - s[j]) / max(s[j + 1] - s[j], 1e-6)
                q[t] = p0[j] + w * (p0[j + 1] - p0[j])
            else:
                q[t] = p0[-1] + (st - s[-1]) * tail                   # extrapolate ahead
        for d in lats:
            r = q.copy()
            if d:
                dq = np.diff(np.concatenate([np.zeros((1, 2)), q]), axis=0)
                nrm = np.linalg.norm(dq, axis=1, keepdims=True)
                # normal of the local heading; fall back to the ego's own +y when
                # the variant is stationary (a stopped plan still has a "left")
                hd = np.where(nrm > 1e-3, dq / np.maximum(nrm, 1e-6),
                              np.array([1.0, 0.0]))
                nvec = np.stack([-hd[:, 1], hd[:, 0]], -1)
                ramp = np.minimum(1.0, np.arange(1, len(q) + 1) / ramp_steps)
                r = q + d * ramp[:, None] * nvec
            out.append(plan_to_pose(r, Tn))
    return np.array(out)


class PlanDataset(Dataset):
    """One item = everything the planner needs for one keyframe, CPU tensors."""

    def __init__(self, pkl_path, vad_dir, cfg: SceneCfg, limit=-1, score_thr=0.3,
                 all_cmds=False, scenes=None):
        infos = pickle.load(open(pkl_path, "rb"))["infos"]
        self.by_tok = {i["token"]: i for i in infos}
        have = {f[:-4] for f in os.listdir(vad_dir) if f.endswith(".npz")}
        bad = vad_dir.rstrip("/") + "_bad.npy"            # corrupt-npz manifest
        if os.path.exists(bad):
            have -= set(np.load(bad).tolist())
        self.infos = [i for i in infos if i["token"] in have
                      and (scenes is None or i["scene_token"] in scenes)]
        if limit > 0:
            self.infos = self.infos[:limit]
        self.vad_dir = vad_dir
        self.cfg = cfg
        self.score_thr = score_thr
        self.all_cmds = all_cmds

    def __len__(self):
        return len(self.infos)

    def _ego_pose_global(self, info):
        t = np.asarray(info["ego2global_translation"], np.float64)
        return t[0], t[1], quaternion_yaw(info["ego2global_rotation"])

    def __getitem__(self, idx):
        info = self.infos[idx]
        cfg = self.cfg
        z = np.load(os.path.join(self.vad_dir, info["token"] + ".npz"))
        l2e_t = np.asarray(info["lidar2ego_translation"], np.float64)
        l2e_yaw = quaternion_yaw(info["lidar2ego_rotation"])
        ex, ey, eyaw = self._ego_pose_global(info)
        T_gl = _se2_inv(_se2((l2e_t[0], l2e_t[1], l2e_yaw))) @ _se2_inv(_se2((ex, ey, eyaw)))

        def g2l(pts_g):
            xy1 = np.c_[np.asarray(pts_g, np.float64).reshape(-1, 2),
                        np.ones(len(np.atleast_2d(pts_g)))]
            return (xy1 @ T_gl.T)[:, :2]

        # ego origin & box-centre poses in the CURRENT lidar frame
        o_xy = g2l(np.array([[ex, ey]]))[0]
        o_yaw = -l2e_yaw
        p0 = np.array([o_xy[0] + EGO_BOX_DX * np.cos(o_yaw),
                       o_xy[1] + EGO_BOX_DX * np.sin(o_yaw), o_yaw])

        # ---- detections (lidar frame, geometric yaw) ----
        det = z["boxes"].astype(np.float64)
        grp = np.array([VAD_LBL_TO_GROUP.get(int(l), -1) for l in z["labels"]])
        keep = (grp >= 0) & (z["scores"] > self.score_thr)
        det, grp = det[keep], grp[keep]
        trajs = z["trajs"].astype(np.float64)[keep]                     # (M, 6, 12)
        d_xy = det[:, :2]
        d_yaw = -det[:, 6] - np.pi / 2
        d_wl = det[:, 3:5]
        d_vel = det[:, 7:9] if det.shape[1] > 8 else np.zeros_like(d_xy)

        # ---- relevance selection in the ego(t) frame, oracle convention ----
        R0inv = _rot(-o_yaw)
        pos_e = (d_xy - o_xy) @ R0inv.T
        score = relevance_score(pos_e, d_yaw - o_yaw, d_vel @ R0inv.T)
        near = np.linalg.norm(pos_e, axis=1) < FOCAL_RADIUS
        sel = np.where(near)[0][np.argsort(-score[near])][:MAX_SURROUNDING]
        A = 1 + len(sel)

        pose_t = np.zeros((A, 3))
        pose_t[0] = p0
        pose_t[1:, :2], pose_t[1:, 2] = d_xy[sel], d_yaw[sel]
        class_ids = np.zeros(A, np.int64)
        class_ids[1:] = np.clip(grp[sel], 0, N_CLASSES - 1)
        role_ids = np.zeros(A, np.int64)
        role_ids[0] = 1

        # ---- neighbour plans: velocity-consistent VAD forecast mode ----
        Tn = len(cfg.traj_offsets)
        fut = np.repeat(pose_t[:, None, :2], Tn, axis=1)                # hold current
        fut_m = np.zeros((A, Tn), np.float32)
        for k, j in enumerate(sel):
            rel = trajs[j].reshape(6, 6, 2).cumsum(axis=1)              # modes x steps
            m_star = int(np.argmin(np.linalg.norm(rel[:, 0] / DT - d_vel[j], axis=1)))
            pos = d_xy[j] + rel[m_star]                                 # (6, 2) lidar
            fut[k + 1, :N_PLAN] = pos
            fut[k + 1, N_PLAN:] = pos[-1]                               # hold last, mask 0
            fut_m[k + 1, :N_PLAN] = 1.0

        # ---- history: ego from odometry (exact), detections const-velocity ----
        Th = len(cfg.hist_offsets)
        hist = np.repeat(pose_t[None, 0, :2], Th, axis=0).copy()        # (Th, 2) ego bc
        hist_m = np.zeros(Th, np.float32)
        tok, chain = info["token"], {}
        for back in range(1, -min(cfg.hist_offsets) + 1):
            tok = self.by_tok.get(tok, {}).get("prev", "")
            if not tok or tok not in self.by_tok:
                break
            chain[-back] = self.by_tok[tok]
        for oi, o in enumerate(cfg.hist_offsets):
            if o in chain:
                px, py, pyaw = self._ego_pose_global(chain[o])
                # past ego BOX centre in global -> current lidar frame
                bc = np.array([px, py]) + _rot(pyaw) @ np.array([EGO_BOX_DX, 0.0])
                hist[oi] = g2l(bc[None])[0]
                hist_m[oi] = 1.0

        def to0(pts):
            return (np.asarray(pts).reshape(-1, 2) - p0[:2]) @ _rot(-p0[2]).T

        neighbor_traj0 = to0(fut).reshape(A, Tn, 2)
        neighbor_pos0 = to0(pose_t[:, :2]).reshape(A, 2)
        hist_traj0 = to0(hist).reshape(Th, 2)

        # ---- pairwise relation features (oracle convention: ego-origin frame) ----
        states = torch.zeros(A, 5)
        states[:, :2] = torch.from_numpy((pose_t[:, :2] - o_xy) @ R0inv.T).float()
        states[:, 2] = torch.from_numpy(pose_t[:, 2] - o_yaw).float()
        relation0 = pairwise_relation_features(
            states, classes=torch.from_numpy(class_ids))[0].float()     # (A, F)

        # ---- VAD BEV crop at the ego actor pose ----
        bev = torch.from_numpy(np.ascontiguousarray(z["bev"])).float().permute(2, 0, 1)
        U0 = crop_warp_local_bev(bev.unsqueeze(0), torch.tensor(p0[None], dtype=torch.float32),
                                 VAD_RANGE, cfg.src_range, cfg.src_hw)  # (1, C, h, w)

        # ---- detection raster in the ego actor frame (static-cost source) ----
        bl = _boxes_to_frame(np.c_[d_xy, d_yaw, d_wl[:, 1], d_wl[:, 0]], p0)
        not_self = np.linalg.norm(bl[:, :2], axis=1) > 1.5
        occ_det = torch.from_numpy(_fill_boxes(cfg.src_hw, cfg.src_range, bl[not_self])).float()

        # ---- candidates: the COMMANDED VAD plan + kinematic fan (ego-origin frame) ----
        # Falling back to v0 = 0 at a scene's first keyframe would collapse the fan
        # to a stationary vocabulary; the ego's own speedometer (lcf_feat[7], what
        # VAD's planning head is itself fed) is the deployment-honest substitute.
        v0 = float(np.linalg.norm(hist_traj0[-1]) / DT) if hist_m[-1] > 0.5 \
            else float(abs(np.asarray(info["gt_ego_lcf_feat"], np.float64)[7]))
        fan = candidate_fan(v0, Tn, DT)                                 # (K, Tn, 3)
        vad_pos = np.asarray(z["ego_fut"], np.float64).cumsum(axis=1)   # (3, 6, 2)
        # VAD's plans (and the pkl's GT plans, and the ST-P3 metric) live in the
        # nuScenes LIDAR frame, where the sensor's ~-90 deg mounting makes FORWARD
        # the +y axis. candidate_fan -- and the whole agent_world stack: crops,
        # footprint, cand_bc, Wc -- are x-forward. Candidates are therefore
        # assembled in the x-forward ACTOR frame and rotated back to LIDAR only at
        # the metric boundary. (Verified: a straight fan candidate scores 13.9 m
        # L2 unrotated vs 1.0 m rotated.)
        to_actor, to_lidar = _rot(-o_yaw).T, _rot(o_yaw).T
        vad_pos = vad_pos @ to_actor                                    # -> actor frame
        vad8 = np.stack([plan_to_pose(vad_pos[c], Tn) for c in range(3)])
        # Upstream always executes the plan for the GIVEN command (VAD.py:422-424).
        # Keeping the other two command plans as selectable candidates would let the
        # planner answer "turn right" with the straight plan -- a different task, and
        # one the collision metric rewards -- so by default only the commanded plan
        # competes with the fan, and it sits at index 0.
        cmd = int(np.argmax(z["ego_cmd"]))
        # vocabulary = the commanded prior, perturbations around it, and the fan.
        # (1.0, 0.0) reproduces the prior exactly, so it sits at index 0.
        anch = anchored_variants(vad_pos[cmd], SPEED_SCALES, LAT_OFFSETS, Tn)
        head = np.concatenate([anch, vad8]) if self.all_cmds else anch
        cand = np.concatenate([head, fan])                              # (C, Tn, 3)
        k_vad = 0
        # Lever arm from the PLAN's reference point to the crop's origin. The plans
        # (VAD's and the pkl's GT alike) track the LIDAR origin, which sits 0.435 m
        # BEHIND the ego box centre -- not 1.40 m, which is the rear-axle offset.
        # Using the wrong one displaces the protected footprint by ~0.97 m.
        b_actor = (p0[:2] - np.zeros(2)) @ _rot(-p0[2]).T                # (2,)
        # plan-reference frame -> box-centre actor frame: the box centre traces
        # ref(t+h) + R(dpsi)*b instead of ref(t+h) + b, so add (R(dpsi) - I) b.
        c_, s_ = np.cos(cand[..., 2]), np.sin(cand[..., 2])
        cand_bc = cand.copy()
        cand_bc[..., 0] += (c_ - 1.0) * b_actor[0] - s_ * b_actor[1]
        cand_bc[..., 1] += s_ * b_actor[0] + (c_ - 1.0) * b_actor[1]

        # ---- GT future boxes for the gt-cost diagnostic, in the EGO ACTOR frame ----
        gb_raw = info["gt_boxes"]
        gmask = (np.asarray(info["valid_flag"], bool)
                 & np.array([n in VAD_CLASSES for n in info["gt_names"]], bool)
                 & (gb_raw[:, 0] > PC_BEV[0]) & (gb_raw[:, 0] < PC_BEV[2])
                 & (gb_raw[:, 1] > PC_BEV[1]) & (gb_raw[:, 1] < PC_BEV[3]))
        gb = info["gt_boxes"][gmask].astype(np.float64)
        gyaw = -(gb[:, 6] + np.pi / 2)
        gfut = info["gt_agent_fut_trajs"][gmask].reshape(-1, 6, 2).cumsum(axis=1) + gb[:, None, :2]
        gfyaw = info["gt_agent_fut_yaw"][gmask].reshape(-1, 6).cumsum(axis=1) + gyaw[:, None]
        gfm = info["gt_agent_fut_masks"][gmask]
        gfut = to0(gfut).reshape(-1, 6, 2)          # lidar -> ego box-centre frame at t
        gfyaw = gfyaw - p0[2]
        gt_feats = np.concatenate([info["gt_agent_fut_trajs"][gmask],
                                   info["gt_agent_fut_masks"][gmask],
                                   info["gt_agent_fut_goal"][gmask][..., None],
                                   info["gt_agent_lcf_feat"][gmask],
                                   info["gt_agent_fut_yaw"][gmask]], axis=-1).astype(np.float32)

        return dict(
            token=info["token"], scene=info["scene_token"],
            fut_valid=bool(info["fut_valid_flag"]), cmd=k_vad,
            U_t=U0.half(), occ_det=occ_det,
            class_ids=torch.from_numpy(class_ids), role_ids=torch.from_numpy(role_ids),
            neighbor_traj0=torch.from_numpy(neighbor_traj0).float(),
            neighbor_mask0=torch.from_numpy(fut_m).float(),
            neighbor_pos0=torch.from_numpy(neighbor_pos0).float(),
            relation0=relation0,
            hist_traj0=torch.from_numpy(hist_traj0).float(),
            hist_mask0=torch.from_numpy(hist_m).float(),
            cand=cand.astype(np.float32), cand_bc=cand_bc.astype(np.float32),
            # same candidates in the LIDAR frame -- the frame the ST-P3 metric,
            # the GT plan and VAD's own output all live in
            cand_lidar=(cand[..., :2] @ to_lidar).astype(np.float32),
            vad_plan=(vad_pos[cmd] @ to_lidar).astype(np.float32),
            b_actor=b_actor.astype(np.float32),
            gt_plan=np.asarray(info["gt_ego_fut_trajs"], np.float32),
            gt_boxes9=np.c_[info["gt_boxes"][gmask],
                            np.nan_to_num(info["gt_velocity"][gmask])].astype(np.float32),
            gt_feats=gt_feats,
            gt_fut_xy=gfut.astype(np.float32), gt_fut_yaw=gfyaw.astype(np.float32),
            gt_fut_mask=gfm.astype(np.float32), gt_lw=gb[:, [4, 3]].astype(np.float32),
            n_actors=A, v0=v0,
        )


class GTPlanDataset(Dataset):
    """Same planner interface, but the world comes from the ORACLE's GT rasters.

    This is the arm that can actually answer criterion 29.4 on this server. The
    released VAD checkpoints perceive at chance here (STATUS.md, "Stage-5c
    corrections" item 5), so a VAD-fed cost measures a broken backbone rather than
    the world model. Holding perception fixed at GT and taking the imitation prior
    from LAW -- which does reproduce its published planning numbers here -- asks
    the design's actual question: given a usable world, does the imagined future
    let a planner pick a better plan than a frozen world does?

    Conditioning stays deployment-honest where it matters: neighbour plans come
    from the Stage-3 motion predictor (``--pred``), not from the future.
    """

    def __init__(self, oracle_pkl, vad_pkl, cfg: SceneCfg, law_npz, limit=-1,
                 pred_path=None):
        from agent_world.train_v6 import SceneDataset
        self.inner = SceneDataset(oracle_pkl, cfg, limit, pred_path=pred_path,
                                  traj_source="pred" if pred_path else "gt")
        self.cfg = cfg
        infos = pickle.load(open(vad_pkl, "rb"))["infos"]
        self.by_tok = {i["token"]: i for i in infos}
        # materialise: an open NpzFile handle does not survive DataLoader forking
        with np.load(law_npz) as z:
            self.law = {k: z[k] for k in z.files}
        if not law_npz:
            self.law = None
        keep = [k for k, sc in enumerate(self.inner.scenes)
                if sc["token"] in self.by_tok
                and (self.law is None or sc["token"] in self.law)]
        self.idx = keep

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = self.idx[i]
        it = self.inner[k]
        scene = self.inner.scenes[k]
        info = self.by_tok[scene["token"]]
        cfg = self.cfg

        # geometry: identical to the VAD path -- the plans (LAW's, VAD's, the GT)
        # all track the LIDAR origin in the LIDAR frame, while every crop, cost and
        # footprint here is x-forward about the ego BOX CENTRE.
        l2e_t = np.asarray(info["lidar2ego_translation"], np.float64)
        l2e_yaw = quaternion_yaw(info["lidar2ego_rotation"])
        o_yaw = -l2e_yaw
        o_xy = -(l2e_t[:2] @ _rot(-l2e_yaw).T)           # ego origin in lidar coords
        p0 = np.array([o_xy[0] + EGO_BOX_DX * np.cos(o_yaw),
                       o_xy[1] + EGO_BOX_DX * np.sin(o_yaw), o_yaw])
        b_actor = p0[:2] @ _rot(-p0[2]).T
        to_actor, to_lidar = _rot(-o_yaw).T, _rot(o_yaw).T

        Tn = len(cfg.traj_offsets)
        prior = (self.law[scene["token"]].astype(np.float64).cumsum(0)
                 if self.law is not None
                 else np.asarray(info["gt_ego_his_trajs"], np.float64)[:1] * 0)
        prior_a = prior @ to_actor
        anch = anchored_variants(prior_a, SPEED_SCALES, LAT_OFFSETS, Tn)
        v0 = float(np.linalg.norm(it["hist_traj"][0, -1]) / DT) \
            if it["hist_mask"][0, -1] > 0.5 else \
            float(abs(np.asarray(info["gt_ego_lcf_feat"], np.float64)[7]))
        cand = np.concatenate([anch, candidate_fan(v0, Tn, DT)])
        c_, s_ = np.cos(cand[..., 2]), np.sin(cand[..., 2])
        cand_bc = cand.copy()
        cand_bc[..., 0] += (c_ - 1.0) * b_actor[0] - s_ * b_actor[1]
        cand_bc[..., 1] += s_ * b_actor[0] + (c_ - 1.0) * b_actor[1]

        # GT future boxes in the ego actor frame, for the ceiling cost
        gb = info["gt_boxes"]
        gm = (np.asarray(info["valid_flag"], bool)
              & np.array([n in VAD_CLASSES for n in info["gt_names"]], bool)
              & (gb[:, 0] > PC_BEV[0]) & (gb[:, 0] < PC_BEV[2])
              & (gb[:, 1] > PC_BEV[1]) & (gb[:, 1] < PC_BEV[3]))
        g = gb[gm].astype(np.float64)
        gyaw = -(g[:, 6] + np.pi / 2)
        gfut = info["gt_agent_fut_trajs"][gm].reshape(-1, 6, 2).cumsum(1) + g[:, None, :2]
        gfut = ((gfut.reshape(-1, 2) - p0[:2]) @ _rot(-p0[2]).T).reshape(-1, 6, 2)
        gt_feats = np.concatenate([info["gt_agent_fut_trajs"][gm],
                                   info["gt_agent_fut_masks"][gm],
                                   info["gt_agent_fut_goal"][gm][..., None],
                                   info["gt_agent_lcf_feat"][gm],
                                   info["gt_agent_fut_yaw"][gm]], -1).astype(np.float32)

        A = int(it["class_ids"].shape[0])
        return dict(
            token=scene["token"], scene=str(scene.get("scene_token", scene["token"])),
            fut_valid=bool(info["fut_valid_flag"]), cmd=0,
            U_t=it["U_t"][:1], occ_det=it["occ_src"][0].float(),
            class_ids=it["class_ids"], role_ids=it["role_ids"],
            neighbor_traj0=it["neighbor_traj"][0].float(),
            neighbor_mask0=it["neighbor_traj_mask"][0].float(),
            neighbor_pos0=it["neighbor_pos"][0].float(),
            relation0=it["relation_feats"][0].float(),
            hist_traj0=it["hist_traj"][0].float(), hist_mask0=it["hist_mask"][0].float(),
            cand=cand.astype(np.float32), cand_bc=cand_bc.astype(np.float32),
            cand_lidar=(cand[..., :2] @ to_lidar).astype(np.float32),
            vad_plan=(prior_a @ to_lidar).astype(np.float32),
            b_actor=b_actor.astype(np.float32),
            gt_plan=np.asarray(info["gt_ego_fut_trajs"], np.float32),
            gt_boxes9=np.c_[g, np.nan_to_num(info["gt_velocity"][gm])].astype(np.float32),
            gt_feats=gt_feats,
            gt_fut_xy=gfut.astype(np.float32),
            gt_fut_yaw=(info["gt_agent_fut_yaw"][gm].reshape(-1, 6).cumsum(1)
                        + gyaw[:, None] - p0[2]).astype(np.float32),
            gt_fut_mask=info["gt_agent_fut_masks"][gm].astype(np.float32),
            gt_lw=g[:, [4, 3]].astype(np.float32),
            n_actors=A, v0=v0,
        )


# ---------------------------------------------------------------------------
# scoring + policies
# ---------------------------------------------------------------------------

def stp3_footprint(tc, b_actor, margin):
    """Mask of the box the METRIC scores, expressed on the box-centre cost grid.

    ST-P3 sweeps a 4.084 x 1.85 m box centred STP3_DX ahead of the trajectory
    point; the trajectory point is the plan's reference (the LIDAR origin), which
    sits ``b_actor`` from the crop's origin.
    """
    cx, cy = STP3_DX - float(b_actor[0]), -float(b_actor[1])
    fp = (((tc[..., 0] - cx).abs() <= STP3_H / 2 + margin) &
          ((tc[..., 1] - cy).abs() <= STP3_W / 2 + margin)).float()
    return fp, fp.sum().clamp_min(1)


@torch.no_grad()
def score_candidates(sys_, s, cfg, tc, margin, device):
    """(C,) mean-footprint costs for wm / static / gt over COST_HORIZONS."""
    fp, fp_n = stp3_footprint(tc, s["b_actor"], margin)
    C = len(s["cand"])
    A = s["n_actors"]
    Tn = len(cfg.traj_offsets)
    ex = lambda t, shape: t.to(device).expand(C, *shape).contiguous()
    b = dict(
        U_t=s["U_t"][None].to(device).expand(C, 1, -1, -1, -1),
        self_traj=torch.zeros(C, 1, Tn, 2, device=device),
        self_traj_mask=torch.ones(C, 1, Tn, device=device),
        neighbor_traj=ex(s["neighbor_traj0"][None, None], (1, A, Tn, 2)),
        neighbor_traj_mask=ex(s["neighbor_mask0"][None, None], (1, A, Tn)),
        neighbor_pos=ex(s["neighbor_pos0"][None, None], (1, A, 2)),
        class_ids=ex(s["class_ids"][None], (A,)),
        role_ids=ex(s["role_ids"][None], (A,)),
        relation_feats=ex(s["relation0"][None, None], (1, A, -1)),
        hist_traj=ex(s["hist_traj0"][None, None], (1, -1, 2)),
        hist_mask=ex(s["hist_mask0"][None, None], (1, -1)),
        actor_mask=torch.ones(C, A, device=device),
    )
    cand_bc = torch.from_numpy(s["cand_bc"]).to(device)
    out = ego_forward(sys_, b, cand_bc[:, :, :2])
    sx0, sx1, sy0, sy1 = cfg.src_range

    # (decoded-field horizon, candidate-pose step) pairs -- exactly the three poses
    # the benchmark scores (1 s, 2 s, 3 s). 3 s is not a trained horizon, so it is
    # read off the closest imagined world (h=8, i.e. 4 s); scene content moves
    # little between 3 s and 4 s relative to the 0.5 m cell size.
    terms = [(2, 1), (4, 3), (8, 5)]
    num = {k: torch.zeros(C, device=device) for k in ("wmd", "wmf", "static", "gt")}
    den = torch.zeros(C, device=device)
    gt_full = torch.zeros(C, device=device)
    cov_last = None
    occ0 = s["occ_det"].to(device)[None].expand(C, -1, -1)
    fp_np, fp_n_np = fp.cpu().numpy(), float(fp_n)
    for ti, (h, step) in enumerate(terms):
        Wc = se2_batch(cand_bc[:, step]).float()                         # future bc -> current bc
        q = analytic_source(Wc, tc)
        inside = ((q[..., 0] > sx0) & (q[..., 0] < sx1) &
                  (q[..., 1] > sy0) & (q[..., 1] < sy1)).float()
        wgt = inside * fp
        m = wgt.sum((-2, -1))                                            # in-window fp mass
        cov = m / fp_n
        cov_last = cov                                                   # binding: the 3 s pose
        dec = sample_field(sys_.occ_dec(out[h], out["_grid_hw"]).float(),
                           q, cfg.src_range)[:, 0].sigmoid()
        res = sample_field(sys_.flow_dec(out[h], out["_grid_hw"]).float(),
                           q, cfg.src_range)
        flow = warp_occupancy(occ0, Wc, tc, cfg.src_range, res)
        stat = warp_occupancy(occ0, Wc, tc, cfg.src_range, None)
        # normalise by IN-WINDOW mass: out-of-window is UNKNOWN, not free. Without
        # this, fast candidates escape the small stage-5 window and look
        # spuriously cheap (measured candidate-rank AUC 0.38 < chance).
        m_ = m.clamp_min(1e-6)
        num["wmd"] += (dec * wgt).sum((-2, -1)) / m_ * cov
        num["wmf"] += (flow * wgt).sum((-2, -1)) / m_ * cov
        num["static"] += (stat * wgt).sum((-2, -1)) / m_ * cov
        den += cov

        # GT ceiling, computed through the SAME weighting so that a shared tau
        # means the same thing for it as for the learned costs; `gt_full` keeps
        # the unrestricted oracle for reference.
        gm = s["gt_fut_mask"][:, step] > 0.5
        g = torch.zeros_like(wgt)
        if gm.any():
            bx = np.c_[s["gt_fut_xy"][gm, step], s["gt_fut_yaw"][gm, step], s["gt_lw"][gm]]
            g = torch.from_numpy(np.stack([
                _fill_boxes(cfg.tgt_hw, cfg.tgt_range,
                            _boxes_to_frame(bx, tuple(np.asarray(s["cand_bc"][c, step],
                                                                 np.float64))))
                for c in range(C)])).to(device).float()
        num["gt"] += (g * wgt).sum((-2, -1)) / m_ * cov
        gt_full += (g * fp).sum((-2, -1)) / fp_n / len(terms)
    # A candidate is judgeable only if the LAST scored pose is visible: judging a
    # fast candidate on its early (still-safe) part alone is exactly how a cost
    # model gets fooled into picking the plan that leaves the window and hits
    # something at 3 s.
    feas = (cov_last >= 0.5).cpu().numpy()
    den_np = den.cpu().numpy()
    costs = {}
    for k in num:
        v = (num[k] / den.clamp_min(1e-6)).cpu().numpy()
        v[den_np < 1e-6] = np.nan
        costs[k] = v
    costs["gtfull"] = gt_full.cpu().numpy()
    return costs, feas


def select(cost, s, param, mode, feas=None):
    """Candidate index for a veto / blend / argmin policy.

    veto   : keep the VAD command plan unless its cost exceeds ``param``; then the
             admissible candidate that deviates least from the VAD plan.
    blend  : argmin(cost + param * deviation-from-VAD-plan) -- the WoTE-style
             imitation-anchored score; param sweeps out the L2/collision Pareto.
    argmin : pure min-cost (progress tie-break) -- diagnostic only.

    ``feas`` marks candidates the cost model can actually evaluate (enough of the
    footprint inside the WM window). The planner ABSTAINS (returns the VAD plan)
    when it cannot judge the VAD plan itself, and never swaps TO a candidate it
    cannot judge -- unknown is neither safe nor dangerous.
    """
    k0 = s["cmd"]
    ok = np.isfinite(cost) if feas is None else (feas & np.isfinite(cost))
    if not ok.any():
        return k0
    # deviation from the imitation prior, in the candidates' own (actor) frame --
    # candidate k0 IS the prior, so this is frame-agnostic by construction
    cand_pos = s["cand"][:, :N_PLAN, :2]
    dev = np.linalg.norm(cand_pos - cand_pos[k0][None], axis=-1).mean(-1)
    if mode == "veto":
        if not ok[k0] or cost[k0] <= param:
            return k0
        adm = ok & (cost <= param)
        idx = np.where(adm)[0] if adm.any() else np.where(ok)[0]
        key = dev[idx] if adm.any() else cost[idx]
        return int(idx[np.argmin(key)])
    if mode == "blend":
        sc = np.where(ok, cost, np.inf) + param * dev
        sc[k0] = (cost[k0] if ok[k0] else 0.0)                           # dev[k0] == 0
        return int(np.argmin(sc))
    prog = np.linalg.norm(s["cand"][:, N_PLAN - 1, :2], axis=-1)
    return int(np.argmin(np.where(ok, cost, np.inf) - 1e-3 * prog))


# ---------------------------------------------------------------------------

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="work_dirs/agentwm/stage5/s5b_full/ckpt.pth")
    ap.add_argument("--pkl", default="data/nuscenes/vad_nuscenes_infos_temporal_val.pkl")
    ap.add_argument("--vad-dir", default="data/agent_world_stage5/vad_base_val")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--taus", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--lams", default="0.01,0.03,0.1,0.3")
    ap.add_argument("--out", default="work_dirs/agentwm/stage5/plan_s5.txt")
    ap.add_argument("--margin", type=float, default=0.0,
                    help="safety margin added to the ST-P3 footprint the cost protects")
    ap.add_argument("--gt-raster", action="store_true",
                    help="perfect-perception arm: GT-raster world + LAW's plan as the "
                         "imitation prior (the only arm that can answer 29.4 here, "
                         "since the released VAD perceives at chance on this server)")
    ap.add_argument("--oracle", default="data/agent_world_oracle/v2_val.pkl")
    ap.add_argument("--law-plans", default="data/agent_world_stage5/law_plans_val.npz")
    ap.add_argument("--pred", default=None,
                    help="motion_v6 pred_val.npz: condition neighbours on PREDICTED "
                         "plans (deployment-honest) instead of GT")
    ap.add_argument("--all-cmds", action="store_true",
                    help="let all 3 VAD command plans compete (non-standard protocol: "
                         "upstream always executes the plan for the GIVEN command)")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    taus = [float(t) for t in args.taus.split(",")]
    lams = [float(t) for t in args.lams.split(",")]

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck["args"]
    cfg = WINDOWS[a.get("window", "small")](rel_velocity=a.get("rel_velocity", False))
    from agent_world.rasterizer_v2 import N_CHANNELS
    sys_ = WMSystem(cfg, a["hidden"], a["layers"], a["heads"], a["enc_stride"],
                    use_class_adapter=not a["no_class_adapter"],
                    use_neighbor_traj=not a["no_neighbor_traj"],
                    use_self_traj=not a["no_self_traj"],
                    use_occ_dec=not a["no_occ_dec"],
                    frame=a.get("frame", "agent"), separate=a.get("separate", "none"),
                    in_channels=N_CHANNELS if args.gt_raster else 256).to(device).eval()
    sys_.load_state_dict(ck["model"])

    if args.gt_raster:
        ds = GTPlanDataset(args.oracle, args.pkl, cfg, args.law_plans, args.limit,
                           pred_path=args.pred)
    else:
        ds = PlanDataset(args.pkl, args.vad_dir, cfg, args.limit, all_cmds=args.all_cmds)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers,
                    collate_fn=lambda x: x[0])
    tc = _cell_centres(cfg.tgt_range, cfg.tgt_hw).float().to(device)

    pm = PlanningMetric()
    costs_names = ("wmf", "wmd", "static", "gt", "gtfull")
    policies = ["vad"] + [f"{c}_argmin" for c in costs_names] + \
        [f"{c}_veto{t}" for c in costs_names for t in taus] + \
        [f"{c}_blend{l}" for c in costs_names for l in lams]
    per = []            # one record per scored sample -- all aggregation happens later
    aucs = {c: [] for c in costs_names}
    vocab = []
    n_valid, n_feas, t0 = 0, 0, time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    jsonl = open(args.out.replace(".txt", "_samples.jsonl"), "w")

    for si, s in enumerate(dl):
        by_name, feas = score_candidates(sys_, s, cfg, tc, args.margin, device)
        # gtfull is the unrestricted oracle -- it alone is exempt from the window
        feas_of = {c: (None if c == "gtfull" else feas) for c in costs_names}
        picks = {"vad": s["cmd"]}
        for c in costs_names:
            cost = by_name[c]
            picks[f"{c}_argmin"] = select(cost, s, 0, "argmin", feas_of[c])
            for t in taus:
                picks[f"{c}_veto{t}"] = select(cost, s, t, "veto", feas_of[c])
            for l in lams:
                picks[f"{c}_blend{l}"] = select(cost, s, l, "blend", feas_of[c])
        if not s["fut_valid"]:
            continue
        n_valid += 1
        n_feas += int(feas[s["cmd"]])
        boxes = _Boxes(torch.from_numpy(s["gt_boxes9"]))
        seg, ped = pm.get_label(boxes, torch.from_numpy(s["gt_feats"])[None])
        occupancy = torch.logical_or(seg, ped)
        gt_pos = torch.from_numpy(s["gt_plan"]).cumsum(0)

        # candidate-ranking diagnostics: TRUE ST-P3 collision per candidate, with
        # the metric's own gt-collide step mask (steps where even the GT ego
        # trajectory 'collides' are excluded -- without this, stationary
        # candidates inherit spurious labels from traffic crossing the protruding
        # ego box and the AUC is meaningless).
        gt_ok = ~pm.evaluate_single_coll(gt_pos, occupancy[0]).numpy()
        lab = np.array([bool((pm.evaluate_single_coll(
            torch.from_numpy(s["cand_lidar"][k, :N_PLAN].copy()),
            occupancy[0]).numpy() & gt_ok).any())
            for k in range(len(s["cand"]))])
        for c in costs_names:
            cost = by_name[c]
            fin = np.isfinite(cost) if c == "gtfull" else (feas & np.isfinite(cost))
            pos, neg = cost[lab & fin], cost[~lab & fin]
            if len(pos) and len(neg):
                aucs[c].append(float((pos[:, None] > neg[None, :]).mean()
                                     + 0.5 * (pos[:, None] == neg[None, :]).mean()))
        # candidate-vocabulary diagnostics: can the fan even express a good plan?
        l2c = np.linalg.norm(s["cand_lidar"][:, :N_PLAN] - gt_pos.numpy()[None],
                             axis=-1).mean(-1)
        vocab.append(dict(floor=float(l2c.min()), vad=float(l2c[s["cmd"]]),
                          floor_feas=float(l2c[feas].min()) if feas.any() else np.nan,
                          frac_col=float(lab.mean()), vad_col=bool(lab[s["cmd"]]),
                          frac_feas=float(feas.mean())))
        jsonl.write(json.dumps(dict(
            token=s["token"], cmd=s["cmd"], v0=round(s["v0"], 2),
            lab=lab.astype(int).tolist(), feas=feas.astype(int).tolist(),
            l2=np.round(l2c, 3).tolist(),
            **{c: np.round(np.nan_to_num(by_name[c], nan=-1.0), 4).tolist()
               for c in costs_names})) + "\n")
        mcache, rec = {}, dict(scene=s["scene"], token=s["token"])
        for p in policies:
            k = picks[p]
            key = "vad" if p == "vad" else k
            if key not in mcache:
                traj = torch.from_numpy(s["cand_lidar"][k, :N_PLAN].copy()) if p != "vad" \
                    else torch.from_numpy(s["vad_plan"].copy())
                mcache[key] = stp3_metrics(pm, traj, gt_pos, occupancy)
            rec[p] = mcache[key]
            rec[p + "|swap"] = float(p != "vad" and k != s["cmd"])
        per.append(rec)
        if (si + 1) % 200 == 0:
            r = (si + 1) / (time.time() - t0)
            print(f"  {si+1}/{len(ds)} ({r:.1f}/s, ETA {(len(ds)-si-1)/r/60:.0f} min)",
                  flush=True)

    jsonl.close()
    json.dump(per, open(args.out.replace(".txt", "_per_sample.json"), "w"))
    head = [f"SELECTION PLANNER (criterion 29.4)  ckpt={args.ckpt}",
            f"samples: {len(ds)} total, {n_valid} fut_valid (metric convention: "
            f"average over valid only)",
            f"candidates: {len(SPEED_SCALES)}x{len(LAT_OFFSETS)} perturbations of the "
            f"COMMANDED VAD plan (index 0 = the plan itself)"
            f"{' + the 2 other command plans' if args.all_cmds else ''}"
            f" + {len(ACCELS)}x{len(YAWRATES)} kinematic fan; cost = mean over "
            f"(decoded horizon, plan step) pairs {[(h, st) for h, st in [(2,1),(4,3),(8,5)]]}"
            f" (= 1 s, 2 s, 3 s poses); footprint = the ST-P3 box, margin {args.margin} m"]
    head.append("candidate rank AUC (gt-masked true collision, judgeable cands): " + "  ".join(
        f"{c}={np.mean(aucs[c]):.3f}(n={len(aucs[c])})" if aucs[c] else f"{c}=n/a"
        for c in costs_names))
    vg = lambda k: np.nanmean([v[k] for v in vocab]) if vocab else float("nan")
    head.append(f"window feasibility: the WM can judge the VAD plan in "
                f"{100*n_feas/max(n_valid,1):.1f}% of valid samples, and "
                f"{100*vg('frac_feas'):.1f}% of all candidates on average "
                f"(the 3 s pose must stay inside the predicted window)")
    head.append(f"candidate vocabulary: L2 floor {vg('floor'):.3f} m "
                f"({vg('floor_feas'):.3f} m among judgeable candidates) vs the VAD "
                f"plan's {vg('vad'):.3f} m; {100*vg('frac_col'):.1f}% of candidates "
                f"truly collide, and the VAD plan collides in "
                f"{100*vg('vad_col'):.1f}% of samples")
    txt = "\n".join(head + report(per, policies, costs_names, args))
    print(txt)
    with open(args.out, "w") as f:
        f.write(txt + "\n")
    print(f"\nreport -> {args.out}")


# ---------------------------------------------------------------------------
# aggregation: scene-disjoint threshold locking + paired scene bootstrap
# ---------------------------------------------------------------------------
L2K = [f"L2_{i}s" for i in (1, 2, 3)]
COLK = [f"box_col_{i}s" for i in (1, 2, 3)]


def _mean(rows, p, keys):
    return np.array([[r[p][k] for k in keys] for r in rows]).mean(0)


def _row(rows, p):
    l2, col = _mean(rows, p, L2K), _mean(rows, p, COLK) * 100
    swap = 100 * np.mean([r[p + "|swap"] for r in rows])
    return (f"{p:<18}{l2[0]:>7.3f}{l2[1]:>7.3f}{l2[2]:>7.3f}{l2.mean():>7.3f}"
            f"{col[0]:>8.3f}{col[1]:>8.3f}{col[2]:>8.3f}{col.mean():>8.3f}{swap:>6.1f}%")


def _boot(rows, p, n=2000, seed=0):
    """Paired scene-cluster bootstrap of (policy - vad), in metric units.

    Keyframes inside a driving scene are 2 Hz samples of the same traffic, so the
    effective n is the number of SCENES, not keyframes; and the two policies are
    evaluated on the same samples, so the paired delta is the statistic with any
    power at all on a signal of a few dozen collision events.
    """
    by = {}
    for r in rows:
        by.setdefault(r["scene"], []).append(r)
    keys = list(by)
    rng = np.random.RandomState(seed)
    d_l2 = np.array([[np.mean([x[p][k] - x["vad"][k] for k in L2K]) for x in v]
                     for v in by.values()], dtype=object)
    d_col = np.array([[np.mean([x[p][k] - x["vad"][k] for k in COLK]) for x in v]
                      for v in by.values()], dtype=object)
    sl2 = np.array([np.mean(v) for v in d_l2])
    scol = np.array([np.mean(v) for v in d_col])
    w = np.array([len(by[k]) for k in keys], float)
    out = {}
    for nm, s_ in (("L2", sl2), ("col", scol)):
        draws = np.empty(n)
        for b in range(n):
            i = rng.randint(0, len(keys), len(keys))
            draws[b] = np.average(s_[i], weights=w[i])
        out[nm] = (np.average(s_, weights=w), np.percentile(draws, 2.5),
                   np.percentile(draws, 97.5))
    return out


def report(per, policies, costs_names, args):
    if not per:
        return ["no scored samples"]
    scenes = sorted({r["scene"] for r in per})
    # deterministic scene-disjoint halves: thresholds are LOCKED on A, reported on B
    calib = set(scenes[0::2])
    A = [r for r in per if r["scene"] in calib]
    B = [r for r in per if r["scene"] not in calib]
    prior_name = "LAW" if getattr(args, "gt_raster", False) else "VAD"
    lines = ["", f"prior row 'vad' = the {prior_name} plan (the imitation prior selected around)",
             f"{'policy':<18}{'L2 1s':>7}{'2s':>7}{'3s':>7}{'avg':>7}"
                 f"{'col 1s':>8}{'2s':>8}{'3s':>8}{'avg':>8}{'swap%':>7}",
             f"--- ALL {len(per)} samples / {len(scenes)} scenes "
             f"(full sweep -- exploratory, NOT a place to read off a winner) ---",
             _row(per, "vad")]
    for p in policies[1:]:
        lines.append(_row(per, p))

    lines += ["", f"--- LOCKED policies: threshold chosen on {len(calib)} calibration "
                  f"scenes ({len(A)} samples), reported on the {len(scenes)-len(calib)} "
                  f"held-out scenes ({len(B)} samples) ---",
              "selection rule (fixed in advance): lowest mean 3 s box-collision on the "
              "calibration half, ties broken by lower mean L2.",
              f"{'policy':<18}{'L2 1s':>7}{'2s':>7}{'3s':>7}{'avg':>7}"
              f"{'col 1s':>8}{'2s':>8}{'3s':>8}{'avg':>8}{'swap%':>7}",
              _row(B, "vad")]
    locked = {}
    for c in costs_names:
        cand = [p for p in policies if p.startswith(c + "_")]
        if not (cand and A and B):
            continue
        best = min(cand, key=lambda p: (round(_mean(A, p, COLK)[-1], 6),
                                        round(_mean(A, p, L2K).mean(), 6)))
        locked[c] = best
        lines.append(_row(B, best))
    if B and locked:
        lines += ["", "paired scene-cluster bootstrap on the held-out half "
                      "(policy - VAD, 95% CI over 2000 scene resamples):"]
        for c, p in locked.items():
            b = _boot(B, p)
            lines.append(
                f"  {p:<16} dL2 {b['L2'][0]:+.3f} [{b['L2'][1]:+.3f}, {b['L2'][2]:+.3f}] m"
                f"   dCol {100*b['col'][0]:+.3f} [{100*b['col'][1]:+.3f}, "
                f"{100*b['col'][2]:+.3f}] %")
        n_col = sum(1 for r in B if any(r["vad"][k] > 0 for k in COLK))
        lines.append(f"  (held-out half carries {n_col} samples where the VAD plan "
                     f"itself collides -- the entire signal a collision claim rests on)")
    return lines


if __name__ == "__main__":
    main()
