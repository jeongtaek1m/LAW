"""Sharp target test: predict future DYNAMIC occupancy (surrounding agents) in the
focal-canonical crop. The GT trajectory's value is explicit here and concentrates
in MOVING agents, so we report IoU overall AND on the moving subset (agents whose
static-copy occupancy IoU < 0.7, i.e. genuine local-world change).

Pass (agent-centric shared WM valid): on the moving subset,
    IoU_correct > IoU_static  AND  IoU_correct > IoU_shuffled  (CIs separated).
"""
import argparse, pickle, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from projects.mmdet3d_plugin.agent_world.oracle_dataset import build_scene_tensors, BevCfg
from projects.mmdet3d_plugin.agent_world.rasterizer import CH_OCC
from projects.mmdet3d_plugin.agent_world.world_model_v2 import AgentCentricWorldModelV2
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.run_oracle import HID, LOCAL_GRID, neighbor_traj_from

OCC_HW = (20, 60)
def occ_grid(U):
    occ = F.adaptive_max_pool2d(U[:, CH_OCC:CH_OCC+1], OCC_HW)[:, 0]
    H, W = OCC_HW; occ[:, H//2-2:H//2+2, W//2-4:W//2+4] = 0
    return (occ > 0.3).float()

class OccDecoder(nn.Module):
    def __init__(self, hidden, grid=LOCAL_GRID):
        super().__init__(); self.grid = grid
        self.up = nn.Sequential(
            nn.ConvTranspose2d(hidden, 64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True), nn.Conv2d(32, 1, 3, 1, 1))
    def forward(self, t):
        N, K, Hd = t.shape
        x = t.transpose(1, 2).reshape(N, Hd, self.grid[0], self.grid[1])
        return F.interpolate(self.up(x), size=OCC_HW, mode='bilinear', align_corners=False)[:, 0]

def per_actor_iou(pred, tgt):  # (N,H,W) binary -> (N,)
    inter = (pred*tgt).sum(dim=(1,2)); union = ((pred+tgt)>0).float().sum(dim=(1,2))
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
    B.append(dict(N=N, in_tok=in_tok, occ_cur=occ_grid(d["U_t"]).to(device),
                  occ_fut={o: occ_grid(d["U_future"][o]).to(device) for o in cfg.horizon_offsets},
                  self_traj=d["self_traj"].to(device), neighbor_traj=d["neighbor_traj"].to(device),
                  fut_ego=d["fut_ego"].to(device), poses=d["focal_pose_t"].to(device),
                  rel=d["relation_feats"].to(device), cls=d["class_ids"].to(device), valid=d["valid"]))
nv = max(1, int(len(B)*0.2)); tr, va = B[:-nv], B[-nv:]
print(f"precomputed {len(B)} ({time.time()-t0:.0f}s); train {len(tr)} val {len(va)}", flush=True)

wm = AgentCentricWorldModelV2(7, HID, LOCAL_GRID[0]*LOCAL_GRID[1], 3, 4, (2,4,6), 3, 6, 10, True).to(device)
dec = OccDecoder(HID).to(device)
opt = torch.optim.Adam(list(wm.parameters())+list(dec.parameters()), lr=1e-3)
for ep in range(a.epochs):
    wm.train(); dec.train()
    for b in tr:
        out = wm(b["in_tok"], b["self_traj"], b["neighbor_traj"], b["cls"], b["rel"]); loss = 0.0
        for o in cfg.horizon_offsets:
            v = b["valid"][o].to(device); tgt = b["occ_fut"][o]
            pos = tgt.sum().clamp_min(1); neg = (1-tgt).sum()
            pw = (neg/pos).clamp(max=50.0)
            bce = F.binary_cross_entropy_with_logits(dec(out[o]), tgt, pos_weight=pw, reduction='none').mean(dim=(1,2))
            loss = loss + (bce*v).sum()/v.sum().clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step()

wm.eval(); dec.eval()
rows = {k: [] for k in ["static", "correct", "shuffled", "removed", "st_static"]}
with torch.no_grad():
    for b in va:
        N = b["N"]
        out = wm(b["in_tok"], b["self_traj"], b["neighbor_traj"], b["cls"], b["rel"])
        perm = torch.randperm(N, device=device); nt_s = neighbor_traj_from(b["fut_ego"][perm], b["poses"])
        out_s = wm(b["in_tok"], nt_s[torch.arange(N), torch.arange(N)], nt_s, b["cls"], b["rel"])
        z = torch.zeros_like(b["self_traj"]); out_z = wm(b["in_tok"], z, torch.zeros_like(b["neighbor_traj"]), b["cls"], b["rel"])
        for o in cfg.horizon_offsets:
            vm = b["valid"][o].to(device) > 0; tgt = b["occ_fut"][o]
            st = per_actor_iou(b["occ_cur"], tgt)
            pc = per_actor_iou((torch.sigmoid(dec(out[o]))>0.5).float(), tgt)
            ps = per_actor_iou((torch.sigmoid(dec(out_s[o]))>0.5).float(), tgt)
            pz = per_actor_iou((torch.sigmoid(dec(out_z[o]))>0.5).float(), tgt)
            for i in range(N):
                if not vm[i]: continue
                rows["static"].append(st[i].item()); rows["correct"].append(pc[i].item())
                rows["shuffled"].append(ps[i].item()); rows["removed"].append(pz[i].item())
                rows["st_static"].append(st[i].item())

st = np.array(rows["st_static"]); mv = st < 0.7   # moving subset
def ci(x, n=1000):
    a = np.array(x); a = a[a==a]
    if len(a)==0: return (float('nan'),)*3
    rng = np.random.RandomState(0); m = [a[rng.randint(0,len(a),len(a))].mean() for _ in range(n)]
    return a.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
def report(mask, title):
    print(f"\n{title}  (n={int(mask.sum())} actor-horizons)")
    for k in ["static","correct","shuffled","removed"]:
        v = np.array(rows[k])[mask]; m,lo,hi = ci(v); print(f"  {k:<10} IoU {m:.4f} [{lo:.4f},{hi:.4f}]")
    mc = ci(np.array(rows["correct"])[mask])[0]; ms = ci(np.array(rows["static"])[mask])[0]; msh = ci(np.array(rows["shuffled"])[mask])[0]
    print(f"  -> correct>static: {mc>ms}   correct>shuffled: {mc>msh}")
print("\n"+"="*66); print("V3 SHARP OCCUPANCY TARGET (future dynamic-actor occupancy IoU; higher=better)"); print("="*66)
report(np.ones(len(st),bool), "[ALL valid agents]")
report(mv, "[MOVING subset: static-copy IoU < 0.7]")
print("="*66)
