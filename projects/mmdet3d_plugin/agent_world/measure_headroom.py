"""No-training diagnostic: how much of the future-occupancy change is the FOCAL's
own ego-motion (analytically known from tau_i) vs NEIGHBOUR independent motion
(what the world model must actually predict)?

  naive static : IoU(O_t , O*_{t+h})                      <- baseline used so far
  analytic warp: IoU(Warp(O_t, tau_i) , O*_{t+h})         <- design Exp-B baseline
  headroom     : analytic-warp -> 1.0 is what neighbour motion can still explain
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import pickle, argparse, numpy as np, torch, torch.nn.functional as F
from agent_world.oracle_dataset import build_scene_tensors, BevCfg
from agent_world.rasterizer import CH_OCC
from agent_world.geometry import se2_matrix, invert_se2

OCC_HW = (20, 60); LOCAL_RANGE = (-30.0, 30.0, -10.0, 10.0)

def occ_grid(U):
    o = F.adaptive_max_pool2d(U[:, CH_OCC:CH_OCC+1], OCC_HW)[:, 0]
    H, W = OCC_HW; o[:, H//2-2:H//2+2, W//2-4:W//2+4] = 0
    return (o > 0.3).float()

def iou(p, t):
    inter = (p*t).sum(dim=(1,2)); union = ((p+t) > 0).float().sum(dim=(1,2))
    return inter/union.clamp_min(1)

def analytic_warp(occ, T):
    """Warp occupancy from focal(t) frame to focal(t+h) frame. T: (N,3,3) maps
    focal(t)->focal(t+h). Backward-sample: out(p) = occ(T^{-1} p)."""
    N, H, W = occ.shape
    lx0, lx1, ly0, ly1 = LOCAL_RANGE
    ys, xs = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float())
    mx = xs/(W-1)*(lx1-lx0)+lx0; my = ys/(H-1)*(ly1-ly0)+ly0        # metric coords of output cells
    pts = torch.stack([mx, my], -1).reshape(1, -1, 2).expand(N, -1, 2)
    Tin = invert_se2(T).float()
    homo = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    src = (homo @ Tin.transpose(-1, -2))[..., :2]                    # metric in focal(t)
    gx = 2*(src[..., 0]-lx0)/(lx1-lx0)-1; gy = 2*(src[..., 1]-ly0)/(ly1-ly0)-1
    grid = torch.stack([gx, gy], -1).reshape(N, H, W, 2)
    return F.grid_sample(occ[:, None], grid, align_corners=True, padding_mode='zeros')[:, 0]

ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
ap.add_argument("--limit", type=int, default=250)
a = ap.parse_args(); cfg = BevCfg()
scenes = pickle.load(open(a.cache, "rb"))["scenes"][:a.limit]
rec = {k: [] for k in ["naive", "warp", "inter"]}
for s in scenes:
    d = build_scene_tensors(s, cfg); N = d["n_focal"]
    if N == 0: continue
    o_cur = occ_grid(d["U_t"]); frames = s["frames"]
    nt, rel = d["neighbor_traj"], d["relation_feats"]
    disp = (nt[:, :, -1, :] - rel[:, :, :2]).norm(dim=-1)
    if N > 1: disp[torch.eye(N, dtype=torch.bool)] = 0
    inter = disp.max(dim=1).values if N > 1 else torch.zeros(N)
    for o in cfg.horizon_offsets:
        tgt = occ_grid(d["U_future"][o]); v = d["valid"][o]
        # focal global pose at t and t+h -> T: focal(t) -> focal(t+h)
        Ts = []
        for k, inst in enumerate(s["focal_inst"]):
            f0, fh = frames[0], frames[o]
            if inst in f0["inst"] and inst in fh["inst"]:
                b0 = f0["boxes"][f0["inst"].index(inst)]; bh = fh["boxes"][fh["inst"].index(inst)]
                T0 = se2_matrix(torch.tensor(b0[0]), torch.tensor(b0[1]), torch.tensor(b0[2]))
                Th = se2_matrix(torch.tensor(bh[0]), torch.tensor(bh[1]), torch.tensor(bh[2]))
                Ts.append(invert_se2(Th) @ T0)
            else:
                Ts.append(torch.eye(3, dtype=torch.float64))
        T = torch.stack(Ts)
        w = analytic_warp(o_cur, T)
        i_naive = iou(o_cur, tgt); i_warp = iou((w > 0.5).float(), tgt)
        for k in range(N):
            if v[k] <= 0: continue
            rec["naive"].append(i_naive[k].item()); rec["warp"].append(i_warp[k].item())
            rec["inter"].append(inter[k].item())

inter = np.array(rec["inter"])
def ci(x, n=500):
    v = np.array(x); rng = np.random.RandomState(0)
    m = [v[rng.randint(0,len(v),len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
def rep(mask, title):
    print(f"\n{title}  (n={int(mask.sum())})")
    for k in ["naive","warp"]:
        m,lo,hi = ci(np.array(rec[k])[mask]); print(f"  {k:<14} IoU {m:.4f} [{lo:.4f},{hi:.4f}]")
    mw = ci(np.array(rec['warp'])[mask])[0]
    print(f"  headroom left for NEIGHBOUR motion: {1-mw:.4f} IoU")
print("="*64); print("HEADROOM: focal ego-motion (analytic) vs neighbour motion"); print("="*64)
rep(np.ones(len(inter),bool), "[ALL agents]")
rep(inter > 3.0, "[INTERACTION subset >3m]")
print("="*64)
