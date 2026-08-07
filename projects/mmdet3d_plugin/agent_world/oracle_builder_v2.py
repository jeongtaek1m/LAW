"""GT-raster oracle cache builder v2 (design Sec. 4, 5, 10, 22; Stage-2 oracle).

Rewrite of :mod:`.oracle_builder` fixing five things that made the v1 cache unable
to support the design's own experiments:

1. **The ego is an actor.**  Design Sec. 4.1 defines the actor set as
   ``{ego, agent_1..agent_N}`` with a *role* token separating ego from
   surrounding traffic; v1 selected focal actors from annotations only, so the
   ego never entered the shared world model and ``role_emb`` was dead code.
   Here actor 0 is always the ego, with its own box, pose chain and futures.

2. **4 s horizon.**  Design Sec. 28 asks for world-model horizons {1, 2, 4} s.
   v1 stored only 7 keyframes (3 s). Here the chain spans offsets -2..+8, i.e.
   1 s of history and 4 s of future at the 2 Hz keyframe rate.

3. **History.**  Needed both for the design's ``e^history`` state embedding and,
   critically, so that velocity (and therefore actor selection) is estimated from
   the PAST. v1 estimated velocity from frame t+1, i.e. from the future.

4. **Interaction-relevance selection** (design Sec. 5) instead of pure nearest
   distance, via :mod:`.relevance` -- and computed from history only.

5. **Scene-disjoint splits.**  Sample tokens are enumerated from the official
   nuScenes ``train``/``val`` scene splits, so a train/val split can never put
   temporally adjacent keyframes of the same scene on both sides. v1 sliced a
   single ordered list, which leaks. This also drops the dependency on the VAD
   ``*_infos_temporal_*.pkl`` files, which are not needed for the oracle.

Storage: instance tokens are interned to int ids and static-map polygons are
memoized on a 25 m grid and shared across samples, which keeps the cache small
enough to hold many thousands of keyframes.

Run::

    python projects/mmdet3d_plugin/agent_world/oracle_builder_v2.py \
        --dataroot data/nuscenes --split train --max-samples 6000 \
        --out data/agent_world_oracle/v2_train.pkl
"""

from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import argparse
import os
import pickle
import time

import numpy as np

from agent_world.rasterizer_v2 import category_to_group, N_CLASSES
from agent_world.relevance import relevance_score

# ---------------------------------------------------------------------------
# Chain / horizon configuration (design Sec. 28: horizons 1, 2, 4 s)
# ---------------------------------------------------------------------------
HIST_OFFSETS = [-2, -1]                  # 1.0 s, 0.5 s of history
FUTURE_OFFSETS = list(range(1, 9))       # 0.5 .. 4.0 s
FRAME_OFFSETS = HIST_OFFSETS + [0] + FUTURE_OFFSETS
HORIZON_OFFSETS = [2, 4, 8]              # seconds: 1, 2, 4
REQUIRED_OFFSETS = [0] + FUTURE_OFFSETS  # history may be missing; the future may not
# EVALUATION needs no future frames at all -- the ST-P3 metric reads gt_ego_fut_trajs /
# gt_agent_fut_* / fut_valid_flag straight out of the pkl. The future chain is a
# TRAINING requirement (the world model's occupancy targets at 1/2/4 s). Building an
# eval cache with --min-future 0 keeps the scene tails the benchmark itself keeps.

MAP_RADIUS = 90.0                        # generous, so one query serves a 25 m cell
MAP_CELL = 25.0
FOCAL_RADIUS = 40.0                      # design Sec. 5: explicit actor range 35-40 m
MAX_SURROUNDING = 8                      # design Sec. 5: ego + top-8

# nuScenes ego vehicle (Renault Zoe). The ego_pose frame origin is the centre of
# the rear axle projected to the ground, so the *box* centre sits ~1.4 m ahead of
# it; without this offset every surrounding actor sees the ego rendered 1.4 m too
# far back in its local crop.
EGO_L, EGO_W = 4.084, 1.730
EGO_BOX_DX = 1.40
EGO_INST = "__EGO__"


def quaternion_yaw(q) -> float:
    from pyquaternion import Quaternion
    v = Quaternion(q).rotate(np.array([1.0, 0.0, 0.0]))
    return float(np.arctan2(v[1], v[0]))


def _ego_pose(nusc, sample):
    sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])
    return np.array(ep["translation"], np.float64), quaternion_yaw(ep["rotation"])


def _frame_boxes(nusc, sample):
    """Annotations of one keyframe in the GLOBAL frame.

    Returns ``(boxes (M,5)[x, y, yaw, l, w], groups (M,), inst_tokens list)``.
    nuScenes ``ann['size']`` is ``[width, length, height]``. Static obstacles
    (barriers, cones, ...) are KEPT with group ``STATIC_OBSTACLE`` -- they belong
    in the world the actors reason about, and the rasterizer puts them in their
    own channel so they never enter the dynamic prediction target.
    """
    boxes, groups, inst = [], [], []
    for a in sample["anns"]:
        ann = nusc.get("sample_annotation", a)
        g = category_to_group(ann["category_name"])
        if g < 0:
            continue
        w, l = float(ann["size"][0]), float(ann["size"][1])
        boxes.append([ann["translation"][0], ann["translation"][1],
                      quaternion_yaw(ann["rotation"]), l, w])
        groups.append(g)
        inst.append(ann["instance_token"])
    if not boxes:
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.int8), []
    return np.array(boxes, np.float32), np.array(groups, np.int8), inst


def _ego_box_global(ego_t, ego_yaw):
    c, s = np.cos(ego_yaw), np.sin(ego_yaw)
    return np.array([ego_t[0] + c * EGO_BOX_DX, ego_t[1] + s * EGO_BOX_DX,
                     ego_yaw, EGO_L, EGO_W], np.float32)


def _map_polys(nmap, cx, cy):
    out = {"drivable": [], "divider": [], "ped_crossing": []}
    recs = nmap.get_records_in_radius(
        cx, cy, MAP_RADIUS, ["drivable_area", "lane_divider", "road_divider", "ped_crossing"])
    for tok in recs.get("drivable_area", []):
        for ptok in nmap.get("drivable_area", tok)["polygon_tokens"]:
            poly = nmap.extract_polygon(ptok)
            out["drivable"].append(np.array(poly.exterior.coords, np.float32))
    for layer in ("lane_divider", "road_divider"):
        for tok in recs.get(layer, []):
            line = nmap.extract_line(nmap.get(layer, tok)["line_token"])
            if not line.is_empty:
                out["divider"].append(np.array(line.coords, np.float32))
    for tok in recs.get("ped_crossing", []):
        poly = nmap.extract_polygon(nmap.get("ped_crossing", tok)["polygon_token"])
        out["ped_crossing"].append(np.array(poly.exterior.coords, np.float32))
    return out


def _to_ego_frame(xy_global, ego_t, ego_yaw):
    c, s = np.cos(-ego_yaw), np.sin(-ego_yaw)
    R = np.array([[c, -s], [s, c]], np.float64)
    return (np.asarray(xy_global, np.float64)[..., :2] - ego_t[:2]) @ R.T


def build(nusc, maps, sample_tokens, verbose=True, min_future=None):
    """Build oracle scenes. Returns ``(scenes, map_store, inst_vocab)``."""
    scenes, map_store, inst_vocab = [], {}, {}
    n_skip_chain = 0
    t0 = time.time()

    def intern(tok):
        i = inst_vocab.get(tok)
        if i is None:
            i = len(inst_vocab)
            inst_vocab[tok] = i
        return i

    for si, tok in enumerate(sample_tokens):
        sample = nusc.get("sample", tok)

        # --- walk the keyframe chain backwards (history) and forwards (future) ---
        chain = {0: sample}
        cur = sample
        for o in range(1, max(FUTURE_OFFSETS) + 1):
            cur = nusc.get("sample", cur["next"]) if (cur is not None and cur["next"]) else None
            chain[o] = cur
        cur = sample
        for o in range(1, -min(HIST_OFFSETS) + 1):
            cur = nusc.get("sample", cur["prev"]) if (cur is not None and cur["prev"]) else None
            chain[-o] = cur
        mf = max(FUTURE_OFFSETS) if min_future is None else min_future
        required = [0] + [o for o in FUTURE_OFFSETS if o <= mf]
        if any(chain[o] is None for o in required):
            n_skip_chain += 1
            continue

        frames = {}
        for o in FRAME_OFFSETS:
            s = chain[o]
            if s is None:
                continue
            et, eyaw = _ego_pose(nusc, s)
            bx, gr, inst = _frame_boxes(nusc, s)
            frames[o] = dict(ego_t=et, ego_yaw=eyaw, timestamp=int(s["timestamp"]),
                             boxes=bx, groups=gr,
                             inst=np.array([intern(i) for i in inst], np.int32))

        f0 = frames[0]
        et0, ey0 = f0["ego_t"], f0["ego_yaw"]

        # --- history-derived velocity in ego(t), for selection only (no leakage) ---
        pos0 = _to_ego_frame(f0["boxes"][:, :2], et0, ey0) if len(f0["boxes"]) else np.zeros((0, 2))
        yaw0 = (f0["boxes"][:, 2] - ey0) if len(f0["boxes"]) else np.zeros((0,))
        vel0 = np.zeros_like(pos0)
        for back in (-1, -2):                       # prefer the tighter finite difference
            if back not in frames:
                continue
            fb = frames[back]
            dt = (f0["timestamp"] - fb["timestamp"]) * 1e-6
            if dt <= 0:
                continue
            idx = {int(v): k for k, v in enumerate(fb["inst"])}
            posb = _to_ego_frame(fb["boxes"][:, :2], et0, ey0) if len(fb["boxes"]) else np.zeros((0, 2))
            got = np.zeros(len(pos0), bool)
            for k, iid in enumerate(f0["inst"]):
                j = idx.get(int(iid))
                if j is not None:
                    vel0[k] = (pos0[k] - posb[j]) / dt
                    got[k] = True
            if got.all():
                break

        # --- focal set: ego (actor 0) + top-K by interaction relevance ---
        focal_inst, focal_score = [EGO_INST], [float("inf")]
        if len(pos0):
            d = np.linalg.norm(pos0, axis=1)
            score = relevance_score(pos0, yaw0, vel0)
            # only genuine traffic participants can be focal actors; static
            # obstacles stay in the scene raster but get no world-model branch.
            cand = np.where((d < FOCAL_RADIUS) & (f0["groups"] < N_CLASSES))[0]
            cand = cand[np.argsort(-score[cand])][:MAX_SURROUNDING]
            focal_inst += [int(f0["inst"][i]) for i in cand]
            focal_score += [float(score[i]) for i in cand]

        # --- static map, memoized on a coarse grid and shared across samples ---
        loc = nusc.get("log", nusc.get("scene", sample["scene_token"])["log_token"])["location"]
        mkey = (loc, int(round(et0[0] / MAP_CELL)), int(round(et0[1] / MAP_CELL)))
        if mkey not in map_store:
            map_store[mkey] = _map_polys(maps[loc], mkey[1] * MAP_CELL, mkey[2] * MAP_CELL)

        scenes.append(dict(token=tok, scene_token=sample["scene_token"], location=loc,
                           frames=frames, focal_inst=focal_inst,
                           focal_score=np.array(focal_score, np.float32), map_key=mkey))
        if verbose and (si + 1) % 200 == 0:
            print(f"  {len(scenes)} scenes / {si + 1} samples, {len(map_store)} map cells "
                  f"({time.time() - t0:.0f}s)", flush=True)
    if verbose:
        print(f"  skipped {n_skip_chain} samples with an incomplete future chain "
              f"(min_future={mf})")
    return scenes, map_store, inst_vocab


def split_sample_tokens(nusc, split: str, stride: int, max_samples: int):
    """Sample tokens from the OFFICIAL nuScenes scene split -> scene-disjoint by construction."""
    from nuscenes.utils import splits as nusplits
    want = set(getattr(nusplits, split))
    tokens = []
    for scene in nusc.scene:
        if scene["name"] not in want:
            continue
        tok = scene["first_sample_token"]
        k = 0
        while tok:
            if k % stride == 0:
                tokens.append(tok)
            tok = nusc.get("sample", tok)["next"]
            k += 1
    return tokens[:max_samples] if max_samples > 0 else tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", default="data/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--split", default="train", choices=["train", "val", "mini_train", "mini_val"])
    ap.add_argument("--stride", type=int, default=1, help="keyframe stride within each scene")
    ap.add_argument("--max-samples", type=int, default=-1)
    ap.add_argument("--min-future", type=int, default=max(FUTURE_OFFSETS),
                    help="keyframes must have this many future keyframes. 8 for a "
                         "training cache (the 4 s horizon); 0 for an evaluation cache, "
                         "which needs no future frames and so keeps the scene tails")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    t0 = time.time()
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    print(f"NuScenes loaded ({time.time() - t0:.0f}s)", flush=True)
    locations = ["singapore-onenorth", "singapore-hollandvillage",
                 "singapore-queenstown", "boston-seaport"]
    maps = {loc: NuScenesMap(dataroot=args.dataroot, map_name=loc) for loc in locations}
    print(f"maps loaded ({time.time() - t0:.0f}s)", flush=True)

    tokens = split_sample_tokens(nusc, args.split, args.stride, args.max_samples)
    print(f"split={args.split} stride={args.stride}: {len(tokens)} sample tokens", flush=True)

    scenes, map_store, vocab = build(nusc, maps, tokens, min_future=args.min_future)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    meta = dict(frame_offsets=FRAME_OFFSETS, hist_offsets=HIST_OFFSETS,
                future_offsets=FUTURE_OFFSETS, horizon_offsets=HORIZON_OFFSETS,
                max_surrounding=MAX_SURROUNDING, focal_radius=FOCAL_RADIUS,
                ego_box=(EGO_L, EGO_W, EGO_BOX_DX), ego_inst=EGO_INST,
                split=args.split, stride=args.stride, version=args.version)
    with open(args.out, "wb") as f:
        pickle.dump(dict(scenes=scenes, map_store=map_store, inst_vocab=vocab, meta=meta), f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    sz = os.path.getsize(args.out) / 1e6
    n_sc = len({s["scene_token"] for s in scenes})
    print(f"saved {len(scenes)} keyframes from {n_sc} nuScenes scenes -> {args.out} "
          f"({sz:.0f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
