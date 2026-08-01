"""FAIR test of trajectory value: FLOW / residual target (design L_flow, 12.7).

The model predicts a per-cell motion field from its local tokens + the joint GT
trajectories, and we WARP the current dynamic occupancy by it:
      O_pred = warp(O_t, flow)          static-copy == zero flow
Both the model and the static baseline start from the SAME crisp current
occupancy, so the decoder-fidelity handicap is removed and only the predicted
MOTION differs. If the agent-centric shared WM is valid:
      IoU_correct > IoU_static  AND  IoU_correct > IoU_shuffled
reported on the INTERACTION subset (neighbours with real relative motion).
"""
import argparse, pickle, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from projects.mmdet3d_plugin.agent_world.oracle_dataset import build_scene_tensors, BevCfg
from projects.mmdet3d_plugin.agent_world.rasterizer import CH_OCC
from projects.mmdet3d_plugin.agent_world.world_model_v2 import AgentCentricWorldModelV2
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.run_oracle import HID, LOCAL_GRID, neighbor_traj_from

OCC_HW = (20, 60)          # 1 m / cell (crop is 20 m x 60 m)
MAX_FLOW = 30.0            # cells
INTERACT_M = 3.0           # neighbour relative displacement threshold (m)

def occ_grid(U):
    occ = F.adaptive_max_pool2d(U[:, CH_OCC:CH_OCC+1], OCC_HW)[:, 0]
    H, W = OCC_HW; occ[:, H//2-2:H//2+2, W//2-4:W//2+4] = 0     # exclude focal centre
    return (occ > 0.3).float()

class FlowDecoder(nn.Module):
    def __init__(self, hidden, grid=LOCAL_GRID):
        super().__init__(); self.grid = grid
        self.up = nn.Sequential(
            nn.ConvTranspose2d(hidden, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True), nn.Conv2d(32, 2, 3, 1, 1))
        nn.init.zeros_(self.up[-1].weight); nn.init.zeros_(self.up[-1].bias)   # start = zero flow = static
    def forward(self, t):
        N, K, Hd = t.shape
        x = t.transpose(1, 2).reshape(N, Hd, self.grid[0], self.grid[1])
        f = F.interpolate(self.up(x), size=OCC_HW, mode='bilinear', align_corners=False)
        return torch.tanh(f) * MAX_FLOW

def warp(occ, flow):
    N, H, W = occ.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=occ.device), torch.arange(W, device=occ.device))
    sx = xs.float()[None] - flow[:, 0]; sy = ys.float()[None] - flow[:, 1]
    grid = torch.stack([2*sx/(W-1)-1, 2*sy/(H-1)-1], dim=-1)
    return F.grid_sample(occ[:, None], grid, align_corners=True, padding_mode='zeros')[:, 0]

def soft_dice_loss(p, t, eps=1.0):
    num = 2*(p*t).sum(dim=(1,2)) + eps; den = p.sum(dim=(1,2)) + t.sum(dim=(1,2)) + eps
    return 1 - num/den

def per_actor_iou(p, t):
    inter = (p*t).sum(dim=(1,2)); union = ((p+t) > 0).float().sum(dim=(1,2))
    return inter/union.clamp_min(1)

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args(); device = a.device if torch.cuda.is_available() else "cpu"
cfg = BevCfg(); scenes = pickle.load(open(a.cache, "rb"))["scenes"]; torch.manual_seed(0)
teacher = GlobalPatchTeacher(7, HID, cfg.local_hw, LOCAL_GRID).to(device)

t0 = time.time(); B = []
for s in scenes:
    d = build_scene_tensors(s, cfg); N = d["n_focal"]
    if N == 0: continue
    with torch.no_grad(): in_tok = teacher(d["U_t"].to(device))
    nt = d["neighbor_traj"]; rel = d["relation_feats"]
    # interaction score: max neighbour relative displacement in the focal frame
    disp = (nt[:, :, -1, :] - rel[:, :, :2]).norm(dim=-1)                  # (N,N)
    eye = torch.eye(N, dtype=torch.bool); disp[eye] = 0
    inter_score = disp.max(dim=1).values if N > 1 else torch.zeros(N)
    B.append(dict(N=N, in_tok=in_tok, occ_cur=occ_grid(d["U_t"]).to(device),
                  occ_fut={o: occ_grid(d["U_future"][o]).to(device) for o in cfg.horizon_offsets},
                  self_traj=d["self_traj"].to(device), neighbor_traj=nt.to(device),
                  fut_ego=d["fut_ego"].to(device), poses=d["focal_pose_t"].to(device),
                  rel=rel.to(device), cls=d["class_ids"].to(device), valid=d["valid"],
                  inter=inter_score.to(device)))
nv = max(1, int(len(B)*0.2)); tr, va = B[:-nv], B[-nv:]
print(f"precomputed {len(B)} ({time.time()-t0:.0f}s); train {len(tr)} val {len(va)}", flush=True)

wm = AgentCentricWorldModelV2(7, HID, LOCAL_GRID[0]*LOCAL_GRID[1], 3, 4, (2,4,6), 3, 6, 10, True).to(device)
dec = FlowDecoder(HID).to(device)
opt = torch.optim.Adam(list(wm.parameters())+list(dec.parameters()), lr=1e-3)
for ep in range(a.epochs):
    wm.train(); dec.train()
    for b in tr:
        out = wm(b["in_tok"], b["self_traj"], b["neighbor_traj"], b["cls"], b["rel"]); loss = 0.0
        for o in cfg.horizon_offsets:
            v = b["valid"][o].to(device); tgt = b["occ_fut"][o]
            pred = warp(b["occ_cur"], dec(out[o]))
            loss = loss + (soft_dice_loss(pred, tgt)*v).sum()/v.sum().clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step()

wm.eval(); dec.eval()
rec = {k: [] for k in ["static","correct","shuffled","removed","inter"]}
with torch.no_grad():
    for b in va:
        N = b["N"]
        out = wm(b["in_tok"], b["self_traj"], b["neighbor_traj"], b["cls"], b["rel"])
        perm = torch.randperm(N, device=device); nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
        out_s = wm(b["in_tok"], nt_s[torch.arange(N), torch.arange(N)], nt_s, b["cls"], b["rel"])
        zt = torch.zeros_like(b["self_traj"]); out_z = wm(b["in_tok"], zt, torch.zeros_like(b["neighbor_traj"]), b["cls"], b["rel"])
        for o in cfg.horizon_offsets:
            vm = b["valid"][o].to(device) > 0; tgt = b["occ_fut"][o]
            i_st = per_actor_iou(b["occ_cur"], tgt)                                  # zero flow
            i_c = per_actor_iou((warp(b["occ_cur"], dec(out[o])) > 0.5).float(), tgt)
            i_s = per_actor_iou((warp(b["occ_cur"], dec(out_s[o])) > 0.5).float(), tgt)
            i_z = per_actor_iou((warp(b["occ_cur"], dec(out_z[o])) > 0.5).float(), tgt)
            for i in range(N):
                if not vm[i]: continue
                rec["static"].append(i_st[i].item()); rec["correct"].append(i_c[i].item())
                rec["shuffled"].append(i_s[i].item()); rec["removed"].append(i_z[i].item())
                rec["inter"].append(b["inter"][i].item())

inter = np.array(rec["inter"])
def ci(x, n=1000):
    v = np.array(x); v = v[v == v]
    if len(v) == 0: return (float('nan'),)*3
    rng = np.random.RandomState(0); m = [v[rng.randint(0,len(v),len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
def report(mask, title):
    print(f"\n{title}   (n={int(mask.sum())} actor-horizons)")
    for k in ["static","correct","shuffled","removed"]:
        m,lo,hi = ci(np.array(rec[k])[mask]); print(f"  {k:<10} IoU {m:.4f} [{lo:.4f},{hi:.4f}]")
    mc = ci(np.array(rec['correct'])[mask])[0]; ms = ci(np.array(rec['static'])[mask])[0]
    msh = ci(np.array(rec['shuffled'])[mask])[0]
    print(f"  -> correct>static: {mc>ms}    correct>shuffled: {mc>msh}")
print("\n"+"="*68); print("V4 FLOW/RESIDUAL TARGET (warp current occupancy; IoU higher=better)"); print("="*68)
report(np.ones(len(inter), bool), "[ALL valid agents]")
report(inter > INTERACT_M, f"[INTERACTION subset: neighbour rel. displacement > {INTERACT_M} m]")
print("="*68)
