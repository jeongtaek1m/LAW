"""Dataset for the true image-input pipeline: raw cameras + oracle supervision.

Extends the GT-perception E2E dataset with (a) the six camera images and their
lidar2img matrices, and (b) each focal actor's pose in the LIDAR frame, which is
where the lifted BEV lives and therefore where the agent-centric crops are taken.
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from agent_world.oracle_dataset_v2 import _se2, _se2_inv, actor_box_global
from agent_world.stage5_data import quaternion_yaw
from agent_world.train_e2e_v7 import E2EDataset, SCENE_LEVEL, collate_e2e

# LIDAR-frame extent of the lifted BEV: nuScenes mounts LIDAR_TOP rotated ~-90 deg,
# so x is LATERAL (+-15 m) and y is LONGITUDINAL (+-30 m) -- VAD's window.
LIFT_RANGE = (-15.0, -30.0, -2.0, 15.0, 30.0, 2.0)

_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(6)
    return _POOL


class E2EImageDataset(E2EDataset):
    def __init__(self, oracle_pkl, vad_pkl, cfg, limit=-1, pred_path=None, scale=0.4):
        super().__init__(oracle_pkl, vad_pkl, cfg, limit, pred_path)
        self.scale = scale

    def __getitem__(self, i):
        out = super().__getitem__(i)
        scene = self.scenes[i]
        info = self.by_tok[scene["token"]]

        import agent_world.extract_vad_feats as E
        E.SCALE = self.scale
        img, meta = E.build_sample(info, _pool())
        out["img"] = img[0]                                        # (6,3,H,W)
        out["lidar2img"] = torch.tensor(np.stack(meta["lidar2img"]), dtype=torch.float32)
        out["img_hw"] = torch.tensor(meta["img_shape"][0][:2], dtype=torch.long)

        # focal actor poses (global) -> the keyframe's LIDAR frame
        f0 = scene["frames"][0]
        l2e_t = np.asarray(info["lidar2ego_translation"], np.float64)
        l2e_yaw = quaternion_yaw(info["lidar2ego_rotation"])
        T = _se2_inv(_se2((l2e_t[0], l2e_t[1], l2e_yaw))) @ \
            _se2_inv(_se2((f0["ego_t"][0], f0["ego_t"][1], f0["ego_yaw"])))
        pose_g = np.stack([actor_box_global(f0, a)[:3] for a in scene["focal_inst"]])
        pl = np.empty_like(pose_g)
        pl[:, :2] = (np.c_[pose_g[:, :2], np.ones(len(pose_g))] @ T.T)[:, :2]
        pl[:, 2] = pose_g[:, 2] - f0["ego_yaw"] - l2e_yaw
        out["pose_lidar"] = torch.tensor(pl, dtype=torch.float32)
        return out


IMG_LEVEL = ("img", "lidar2img", "img_hw")


def collate_img(batch):
    imgs = {k: torch.stack([b.pop(k) for b in batch]) for k in IMG_LEVEL}
    out = collate_e2e(batch)
    out.update(imgs)
    out["img_hw"] = tuple(int(v) for v in out["img_hw"][0])
    out["img_shape"] = [[(int(out["img_hw"][0]), int(out["img_hw"][1]), 3)] * 6
                        for _ in range(len(batch))]
    out["lidar2img_list"] = [list(out["lidar2img"][i].numpy()) for i in range(len(batch))]
    return out
