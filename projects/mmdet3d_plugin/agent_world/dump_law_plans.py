"""Dump LAW's per-keyframe ego plan, to serve as the planner's imitation prior.

Why LAW and not VAD: on THIS server the released VAD checkpoints produce
degenerate perception (detection recall at chance -- see STATUS.md "Stage-5c
corrections", item 5), so a selection planner built on VAD would be measuring a
broken backbone. LAW reproduces its paper numbers here through its own unmodified
eval path (L2 0.283/0.579/0.989), so its plans are a trustworthy prior to select
around.

LAW is perception-free and works in a per-VIEW query feature space rather than
BEV, so it supplies the PRIOR but not the cost; the cost still comes from the
agent-centric BEV world model.

Run::

    python projects/mmdet3d_plugin/agent_world/dump_law_plans.py \
        --config projects/configs/law/default.py --ckpt ckpts/LAW.pth \
        --out data/agent_world_stage5/law_plans_val.npz
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="projects/configs/law/default.py")
    ap.add_argument("--ckpt", default="ckpts/LAW.pth")
    ap.add_argument("--out", default="data/agent_world_stage5/law_plans_val.npz")
    ap.add_argument("--limit", type=int, default=-1)
    args = ap.parse_args()

    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    import importlib
    importlib.import_module("projects.mmdet3d_plugin")
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(args.config)
    if cfg.get("plugin_dir"):
        importlib.import_module(cfg.plugin_dir.replace("/", ".").rstrip("."))
    cfg.model.train_cfg = None
    cfg.data.test.pop("samples_per_gpu", None)         # as tools/test.py does
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=4,
                              dist=False, shuffle=False)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model = MMDataParallel(model.cuda().eval(), device_ids=[0])

    # The plan is produced inside simple_test_pts and only surfaces in the metric
    # call, so intercept the head and key on the sample token from img_metas.
    head = model.module.pts_bbox_head
    orig, plans, pending = head.forward, {}, {}

    def wrapped(img_feat, img_metas, *a, **kw):
        out = orig(img_feat, img_metas, *a, **kw)
        m = img_metas
        while isinstance(m, (list, tuple)):
            m = m[0]
        tok = m.get("sample_idx") or m.get("token")
        # (T, 2) per-step offsets in the LIDAR frame, exactly as the metric
        # consumes them (LAW cumsums this before scoring)
        pending[tok] = np.asarray(out[0][0].detach().float().cpu(), np.float32)
        return out

    head.forward = wrapped

    t0 = time.time()
    n = len(dataset) if args.limit <= 0 else min(args.limit, len(dataset))
    with torch.no_grad():
        for i, data in enumerate(loader):
            if i >= n:
                break
            model(return_loss=False, rescale=True, **data)
            plans.update(pending)
            pending.clear()
            if (i + 1) % 200 == 0:
                r = (i + 1) / (time.time() - t0)
                print(f"  {i+1}/{n} ({r:.1f}/s, ETA {(n-i-1)/r/60:.0f} min)", flush=True)

    plans = {k: v for k, v in plans.items() if k}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **plans)
    print(f"dumped {len(plans)} plans -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
