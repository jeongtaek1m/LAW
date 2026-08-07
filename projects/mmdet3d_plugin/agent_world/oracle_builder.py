"""Build GT-raster oracle scene data from the RAW nuScenes annotations.

For each keyframe sample we extract, using the nuScenes devkit (not the VAD pkl
``gt_attr_labels`` deltas), the *real* annotations at the current frame and at
future keyframes, matched across time by ``instance_token`` (design Section 22
"GT instance IDs"; Risk 7: no nearest-neighbour matching). Everything is stored
in the GLOBAL frame plus per-frame ego poses, so the dataset can rasterize the
full scene into ego(t) / ego(t+h) frames and crop into focal-agent frames.

Run (inside the ``vad`` env)::

    python projects/mmdet3d_plugin/agent_world/oracle_builder.py \
        --num-samples 700 --out data/agent_world_oracle/cache_train.pkl
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from agent_world.rasterizer import category_to_group

# future keyframe offsets to store (0.5 s apart @ 2 Hz): 0..6 -> 0..3 s.
# horizon targets use offsets {2,4,6} = {1,2,3} s; offsets 1..6 give a length-6 trajectory.
FRAME_OFFSETS = list(range(0, 7))
HORIZON_OFFSETS = [2, 4, 6]          # seconds: 1, 2, 3
MAP_RADIUS = 55.0
FOCAL_RADIUS = 40.0                  # design: explicit world-model actor range ~35-40 m
MAX_FOCAL = 8                        # ego + top-8; here focal = surrounding agents


def quaternion_yaw(q) -> float:
    from pyquaternion import Quaternion
    q = Quaternion(q)
    v = q.rotate(np.array([1.0, 0.0, 0.0]))
    return float(np.arctan2(v[1], v[0]))


def _ego_pose(nusc, sample):
    sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    ep = nusc.get('ego_pose', sd['ego_pose_token'])
    return np.array(ep['translation'], dtype=np.float64), quaternion_yaw(ep['rotation'])


def _frame_boxes(nusc, sample):
    """All annotations of a sample in GLOBAL frame: boxes (M,5)[x,y,yaw,l,w], groups, inst."""
    boxes, groups, inst = [], [], []
    for a in sample['anns']:
        ann = nusc.get('sample_annotation', a)
        g = category_to_group(ann['category_name'])
        x, y = ann['translation'][0], ann['translation'][1]
        yaw = quaternion_yaw(ann['rotation'])
        w, l = ann['size'][0], ann['size'][1]
        boxes.append([x, y, yaw, l, w]); groups.append(g); inst.append(ann['instance_token'])
    if not boxes:
        return np.zeros((0, 5), np.float32), np.zeros((0,), np.int64), []
    return np.array(boxes, np.float32), np.array(groups, np.int64), inst


def _map_polys_global(nmap, cx, cy):
    """Static map polylines (global frame) near (cx,cy): drivable/divider/ped_crossing."""
    out = {"drivable": [], "divider": [], "ped_crossing": []}
    try:
        recs = nmap.get_records_in_radius(cx, cy, MAP_RADIUS,
                                          ['drivable_area', 'lane_divider', 'road_divider', 'ped_crossing'])
        for tok in recs.get('drivable_area', []):
            rec = nmap.get('drivable_area', tok)
            for ptok in rec['polygon_tokens']:
                poly = nmap.extract_polygon(ptok)
                out['drivable'].append(np.array(poly.exterior.coords, np.float32))
        for layer in ('lane_divider', 'road_divider'):
            for tok in recs.get(layer, []):
                line = nmap.extract_line(nmap.get(layer, tok)['line_token'])
                if not line.is_empty:
                    out['divider'].append(np.array(line.coords, np.float32))
        for tok in recs.get('ped_crossing', []):
            poly = nmap.extract_polygon(nmap.get('ped_crossing', tok)['polygon_token'])
            out['ped_crossing'].append(np.array(poly.exterior.coords, np.float32))
    except Exception as e:  # map is best-effort (design "if possible")
        out['_error'] = str(e)
    return out


def build_cache(nusc, maps, sample_tokens, verbose=True):
    scenes = []
    t0 = time.time()
    for si, tok in enumerate(sample_tokens):
        sample = nusc.get('sample', tok)
        loc = nusc.get('log', nusc.get('scene', sample['scene_token'])['log_token'])['location']
        nmap = maps[loc]

        # walk the future keyframe chain
        chain = [sample]
        cur = sample
        for _ in range(FRAME_OFFSETS[-1]):
            cur = nusc.get('sample', cur['next']) if (cur is not None and cur['next']) else None
            chain.append(cur)
        if any(chain[o] is None for o in HORIZON_OFFSETS):
            continue  # need the full horizon for a clean oracle sample

        frames = []
        for o in FRAME_OFFSETS:
            s = chain[o]
            et, eyaw = _ego_pose(nusc, s)
            bx, gr, inst = _frame_boxes(nusc, s)
            frames.append(dict(ego_t=et, ego_yaw=eyaw, boxes=bx, groups=gr, inst=inst))

        # focal selection at t: dynamic agents within radius, nearest first
        et0, eyaw0 = frames[0]['ego_t'], frames[0]['ego_yaw']
        c, s = np.cos(-eyaw0), np.sin(-eyaw0)
        R = np.array([[c, -s], [s, c]])
        bx0, gr0, inst0 = frames[0]['boxes'], frames[0]['groups'], frames[0]['inst']
        focal = []
        if len(bx0):
            ego_xy = (bx0[:, :2] - et0[:2]) @ R.T
            dist = np.linalg.norm(ego_xy, axis=1)
            cand = [i for i in range(len(bx0)) if gr0[i] >= 0 and dist[i] < FOCAL_RADIUS]
            cand.sort(key=lambda i: dist[i])
            focal = cand[:MAX_FOCAL]
        if not focal:
            continue
        focal_inst = [inst0[i] for i in focal]

        mp = _map_polys_global(nmap, et0[0], et0[1])
        scenes.append(dict(token=tok, location=loc, frames=frames,
                           focal_inst=focal_inst, map_polys=mp))
        if verbose and (si + 1) % 50 == 0:
            print(f"  built {len(scenes)} scenes from {si + 1} samples "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataroot', default='/data1/nuscenes')
    ap.add_argument('--pkl', default='data/nuscenes/vad_nuscenes_infos_temporal_train.pkl')
    ap.add_argument('--num-samples', type=int, default=700)
    ap.add_argument('--stride', type=int, default=1, help='subsample the split')
    ap.add_argument('--out', default='data/agent_world_oracle/cache_train.pkl')
    args = ap.parse_args()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    t0 = time.time()
    nusc = NuScenes(version='v1.0-trainval', dataroot=args.dataroot, verbose=False)
    print(f"NuScenes loaded ({time.time() - t0:.0f}s)")
    locations = ['singapore-onenorth', 'singapore-hollandvillage',
                 'singapore-queenstown', 'boston-seaport']
    maps = {loc: NuScenesMap(dataroot=args.dataroot, map_name=loc) for loc in locations}

    infos = pickle.load(open(args.pkl, 'rb'))['infos']
    tokens = [infos[i]['token'] for i in range(0, len(infos), args.stride)][:args.num_samples]
    print(f"processing {len(tokens)} sample tokens...")

    scenes = build_cache(nusc, maps, tokens)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(dict(scenes=scenes,
                         meta=dict(frame_offsets=FRAME_OFFSETS,
                                   horizon_offsets=HORIZON_OFFSETS,
                                   max_focal=MAX_FOCAL)), f)
    print(f"saved {len(scenes)} oracle scenes -> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
