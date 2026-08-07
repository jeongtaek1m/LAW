"""Extract frozen-VAD features for Stage 5 -- upstream-faithful, fork-free.

The fork's dataset emits LAW's 2-frame queue whose ``union2one`` REPLACES the
absolute can_bus pose with frame deltas; upstream ``VAD.forward_test`` expects
absolutes and re-derives deltas itself, so feeding fork batches double-deltas the
ego motion and wrecks the temporal BEV. This extractor therefore skips the fork's
data path entirely: it rebuilds each sample from the VAD pkl exactly as the
upstream ``get_data_info`` + test pipeline would (image 0.4x resize, pad /32,
ImageNet norm, lidar2img composition, absolute can_bus), and drives the model
manually::

    img_feats = model.extract_feat(img, metas)
    outs      = model.pts_bbox_head(img_feats, metas, prev_bev, ego_his, ego_lcf)
    bboxes    = model.pts_bbox_head.get_bboxes(outs, metas)
    prev_bev  = outs['bev_embed']            # streamed scene-sequentially

with forward_test's can_bus delta bookkeeping replicated verbatim. No GT enters
the dump; per keyframe it saves the learned BEV, detections, multi-mode agent
forecasts, and the per-command ego plans.

Run (ssr env)::

    PYTHONPATH=. python projects/mmdet3d_plugin/agent_world/extract_vad_feats.py \
        --split val --out data/agent_world_stage5/vad_tiny_val --device cuda:3
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, ".")

CAMS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
SCALE = 0.4          # overwritten from the config's RandomScaleImageMultiViewImage
PAD = 32


def quaternion_yaw(q) -> float:
    from pyquaternion import Quaternion
    v = Quaternion(q).rotate(np.array([1.0, 0.0, 0.0]))
    return float(np.arctan2(v[1], v[0]))


def build_sample(info, pool):
    """One keyframe -> (img tensor (1,6,3,H,W), img_metas dict) in upstream format."""
    import mmcv
    from mmdet3d.core.bbox import Box3DMode, LiDARInstance3DBoxes

    paths = [info["cams"][c]["data_path"] for c in CAMS]
    imgs = list(pool.map(lambda p: mmcv.imread(p), paths))       # BGR uint8

    lidar2img = []
    for c in CAMS:
        cam = info["cams"][c]
        l2c_r = np.linalg.inv(cam["sensor2lidar_rotation"])
        l2c_t = cam["sensor2lidar_translation"] @ l2c_r.T
        rt = np.eye(4)
        rt[:3, :3] = l2c_r.T
        rt[3, :3] = -l2c_t
        viewpad = np.eye(4)
        viewpad[:3, :3] = cam["cam_intrinsic"]
        lidar2img.append(viewpad @ rt.T)

    out_imgs, out_l2i = [], []
    for img, l2i in zip(imgs, lidar2img):
        h, w = img.shape[:2]
        img = mmcv.imresize(img, (int(w * SCALE), int(h * SCALE)))
        s = np.eye(4)
        s[0, 0] = s[1, 1] = SCALE
        out_l2i.append(s @ l2i)
        img = mmcv.imnormalize(img.astype(np.float32), MEAN, STD, to_rgb=True)
        ph = (img.shape[0] + PAD - 1) // PAD * PAD
        pw = (img.shape[1] + PAD - 1) // PAD * PAD
        img = mmcv.impad(img, shape=(ph, pw), pad_val=0)
        out_imgs.append(img)
    img_shape = [(im.shape[0], im.shape[1], 3) for im in out_imgs]
    img_t = torch.from_numpy(np.stack(out_imgs)).permute(0, 3, 1, 2)[None]   # (1,6,3,H,W)

    can_bus = np.array(info["can_bus"], np.float64).copy()
    can_bus[:3] = info["ego2global_translation"]
    can_bus[3:7] = info["ego2global_rotation"]
    patch_deg = quaternion_yaw(info["ego2global_rotation"]) / np.pi * 180
    if patch_deg < 0:
        patch_deg += 360
    can_bus[-2] = patch_deg / 180 * np.pi
    can_bus[-1] = patch_deg

    meta = dict(
        scene_token=info["scene_token"], sample_idx=info["token"],
        can_bus=can_bus, lidar2img=out_l2i, img_shape=img_shape,
        box_type_3d=LiDARInstance3DBoxes, box_mode_3d=Box3DMode.LIDAR,
    )
    return img_t, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/configs/VAD/VAD_tiny_e2e.py")
    ap.add_argument("--ckpt", default="ckpts/VAD_tiny.pth")
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-thr", type=float, default=0.25)
    ap.add_argument("--stride", type=int, default=1,
                    help="dump every k-th keyframe; the temporal stream still sees all")
    ap.add_argument("--pool", type=int, default=0,
                    help="avg-pool the BEV grid to this side length (base: 200 -> 100)")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--scale", type=float, default=None,
                    help="image resize factor; default = the config's own "
                         "RandomScaleImageMultiViewImage scale (tiny 0.4, base 0.8). "
                         "Hard-coding this to the tiny value silently runs base at "
                         "half resolution -- the features and ego plans are then not "
                         "the checkpoint's, and nothing downstream is comparable to "
                         "the published numbers.")
    ap.add_argument("--shard", default="0/1",
                    help="'i/n': process only scenes whose index %% n == i, so several "
                         "GPUs can extract in parallel. Sharding is BY SCENE because "
                         "the BEV stream is temporal (prev_bev must follow the scene).")
    args = ap.parse_args()

    import pickle

    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model
    import importlib
    importlib.import_module("projects.mmdet3d_plugin")

    cfg = Config.fromfile(args.config)
    global SCALE
    if args.scale is not None:
        SCALE = args.scale
    else:
        found = [s for t in cfg.test_pipeline + cfg.get("train_pipeline", [])
                 if t.get("type") == "RandomScaleImageMultiViewImage"
                 for s in t["scales"]]
        for t in cfg.test_pipeline:                     # test-time transforms may nest
            for tt in t.get("transforms", []):
                if tt.get("type") == "RandomScaleImageMultiViewImage":
                    found += list(tt["scales"])
        assert found, f"no image scale found in {args.config}; pass --scale"
        SCALE = float(found[0])
    print(f"image scale = {SCALE} (from {'--scale' if args.scale else args.config})",
          flush=True)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = model.to(args.device).eval()

    pkl = f"data/nuscenes/vad_nuscenes_infos_temporal_{args.split}.pkl"
    infos = pickle.load(open(pkl, "rb"))["infos"]
    infos = sorted(infos, key=lambda x: (x["scene_token"], x["timestamp"]))
    if args.limit > 0:
        infos = infos[:args.limit]
    si, sn = (int(v) for v in args.shard.split("/"))
    if sn > 1:
        order = {t: k for k, t in enumerate(dict.fromkeys(i["scene_token"] for i in infos))}
        infos = [i for i in infos if order[i["scene_token"]] % sn == si]
        print(f"shard {si}/{sn}: {len(infos)} keyframes", flush=True)

    os.makedirs(args.out, exist_ok=True)
    pool = ThreadPoolExecutor(6)
    prev = dict(scene=None, bev=None, pos=None, angle=None)
    manifest, t0 = [], time.time()

    for i, info in enumerate(infos):
        img, meta = build_sample(info, pool)
        # forward_test's temporal bookkeeping, replicated verbatim
        if meta["scene_token"] != prev["scene"]:
            prev["bev"] = None
        prev["scene"] = meta["scene_token"]
        tmp_pos = meta["can_bus"][:3].copy()
        tmp_angle = float(meta["can_bus"][-1])
        if prev["bev"] is not None:
            meta["can_bus"][:3] -= prev["pos"]
            meta["can_bus"][-1] -= prev["angle"]
        else:
            meta["can_bus"][:3] = 0
            meta["can_bus"][-1] = 0

        with torch.no_grad():
            dev = args.device
            ego_his = torch.tensor(info["gt_ego_his_trajs"], dtype=torch.float32,
                                   device=dev)[None]                      # (1,2,2)
            ego_lcf = torch.tensor(info["gt_ego_lcf_feat"], dtype=torch.float32,
                                   device=dev)[None, None]                # (1,1,9)
            feats = model.extract_feat(img=img.to(dev), img_metas=[meta])
            outs = model.pts_bbox_head(feats, [meta], prev_bev=prev["bev"],
                                       ego_his_trajs=ego_his, ego_lcf_feat=ego_lcf)
            bbox_list = model.pts_bbox_head.get_bboxes(outs, [meta], rescale=True)

        prev["bev"] = outs["bev_embed"]
        prev["pos"] = tmp_pos
        prev["angle"] = tmp_angle
        if i % args.stride:
            continue

        bboxes, scores, labels, trajs = bbox_list[0][:4]
        mask = (scores > args.score_thr).cpu().numpy()
        n_side = int(np.sqrt(outs["bev_embed"].shape[0]))
        bev = outs["bev_embed"].reshape(n_side, -1, outs["bev_embed"].shape[-1])
        if args.pool and n_side > args.pool:
            k = n_side // args.pool
            bev = bev.permute(2, 0, 1)[None]
            bev = torch.nn.functional.avg_pool2d(bev, k)[0].permute(1, 2, 0)
        np.savez_compressed(
            os.path.join(args.out, f"{info['token']}.npz"),
            bev=bev.half().cpu().numpy(),
            boxes=bboxes.tensor.cpu().numpy()[mask].astype(np.float32),
            scores=scores.cpu().numpy()[mask].astype(np.float32),
            labels=labels.cpu().numpy()[mask].astype(np.int16),
            trajs=np.asarray(trajs.cpu())[mask].astype(np.float32),
            ego_fut=np.asarray(outs["ego_fut_preds"][0].cpu(), np.float32),
            ego_cmd=np.asarray(info["gt_ego_fut_cmd"], np.float32),
        )
        manifest.append(info["token"])
        if (i + 1) % 200 == 0:
            r = (i + 1) / (time.time() - t0)
            print(f"  {i+1}/{len(infos)} ({r:.2f}/s, ETA {(len(infos)-i-1)/r/60:.0f} min)",
                  flush=True)
    name = "manifest.txt" if sn == 1 else f"manifest_{si}of{sn}.txt"
    with open(os.path.join(args.out, name), "w") as f:
        f.write("\n".join(manifest))
    print(f"done: {len(manifest)} keyframes -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
