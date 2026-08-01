"""Ego-clean oracle test, arms designed for PAIRED analysis.

Single-variable A/B:
  * ego motion removed ANALYTICALLY (Warp(O_t, tau_i)); baseline = analytic warp.
  * shuffle / removal perturb ONLY NEIGHBOUR trajectories (self kept correct).
  * `tok_pos` (spatial grounding) is ALWAYS constructed so the RNG stream is
    bit-identical across arms; --no-tokpos only zeroes+freezes it.
  * evaluation shuffle permutations are DETERMINISTIC per scene index and shared by
    every arm/seed -> `neighbour-shuffled` is literally the same condition.
  * fixed checkpoint rule: evaluate the final model after exactly --epochs epochs.
  * per-sample records dumped to npz for scene-level PAIRED bootstrap.
"""
import argparse, pickle, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from projects.mmdet3d_plugin.agent_world.oracle_dataset import build_scene_tensors, BevCfg
from projects.mmdet3d_plugin.agent_world.rasterizer import CH_OCC
from projects.mmdet3d_plugin.agent_world.world_model_v2 import AgentCentricWorldModelV2
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.geometry import se2_matrix, invert_se2
from projects.mmdet3d_plugin.agent_world.run_oracle import HID, LOCAL_GRID, neighbor_traj_from

OCC_HW = (20, 60); LOCAL_RANGE = (-30., 30., -10., 10.); MAX_RES = 20.0
EVAL_PERM_SEED = 20260723

def occ_grid(U):
    o = F.adaptive_max_pool2d(U[:, CH_OCC:CH_OCC+1], OCC_HW)[:, 0]
    H, W = OCC_HW; o[:, H//2-2:H//2+2, W//2-4:W//2+4] = 0
    return (o > 0.3).float()

def _cells(N, dev):
    H, W = OCC_HW; lx0, lx1, ly0, ly1 = LOCAL_RANGE
    ys, xs = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float())
    return torch.stack([xs/(W-1)*(lx1-lx0)+lx0, ys/(H-1)*(ly1-ly0)+ly0], -1).reshape(1,-1,2).expand(N,-1,2)

def sample_src(occ, T, res=None):
    N, H, W = occ.shape; lx0, lx1, ly0, ly1 = LOCAL_RANGE
    pts = _cells(N, occ.device); Tin = invert_se2(T).to(occ.dtype).to(occ.device)
    homo = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    src = (homo @ Tin.transpose(-1, -2))[..., :2]
    if res is not None: src = src - res.permute(0,2,3,1).reshape(N,-1,2)
    grid = torch.stack([2*(src[...,0]-lx0)/(lx1-lx0)-1, 2*(src[...,1]-ly0)/(ly1-ly0)-1], -1).reshape(N,H,W,2)
    return F.grid_sample(occ[:,None], grid, align_corners=True, padding_mode='zeros')[:,0]

class ResidualFlow(nn.Module):
    def __init__(self, hidden, grid=LOCAL_GRID):
        super().__init__(); self.grid = grid
        self.up = nn.Sequential(nn.ConvTranspose2d(hidden,64,4,2,1), nn.ReLU(True),
                                nn.ConvTranspose2d(64,32,4,2,1), nn.ReLU(True), nn.Conv2d(32,2,3,1,1))
        nn.init.zeros_(self.up[-1].weight); nn.init.zeros_(self.up[-1].bias)
    def forward(self, t):
        N,K,Hd = t.shape
        x = t.transpose(1,2).reshape(N,Hd,self.grid[0],self.grid[1])
        return torch.tanh(F.interpolate(self.up(x), size=OCC_HW, mode='bilinear', align_corners=False))*MAX_RES

def dice(p,t,eps=1.): return 1-(2*(p*t).sum((1,2))+eps)/(p.sum((1,2))+t.sum((1,2))+eps)
def iou(p,t): return (p*t).sum((1,2))/((p+t)>0).float().sum((1,2)).clamp_min(1)

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="data/agent_world_oracle/cache_big.pkl")
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--limit", type=int, default=1200); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-tokpos", action="store_true"); ap.add_argument("--out", required=True)
a = ap.parse_args(); dev = a.device if torch.cuda.is_available() else "cpu"
cfg = BevCfg(); scenes = pickle.load(open(a.cache,"rb"))["scenes"][:a.limit]
torch.manual_seed(a.seed)
teacher = GlobalPatchTeacher(7, HID, cfg.local_hw, LOCAL_GRID).to(dev)

t0=time.time(); B=[]
for s in scenes:
    d = build_scene_tensors(s, cfg); N = d["n_focal"]
    if N == 0: continue
    with torch.no_grad(): tok = teacher(d["U_t"].to(dev))
    fr=s["frames"]; nt=d["neighbor_traj"]; rel=d["relation_feats"]
    disp=(nt[:,:,-1,:]-rel[:,:,:2]).norm(dim=-1)
    if N>1: disp[torch.eye(N,dtype=torch.bool)]=0
    nbr = disp.max(1).values if N>1 else torch.zeros(N)
    Ts,ed={},{}
    for o in cfg.horizon_offsets:
        M,e=[],[]
        for inst in s["focal_inst"]:
            f0,fh=fr[0],fr[o]
            if inst in f0["inst"] and inst in fh["inst"]:
                b0=f0["boxes"][f0["inst"].index(inst)]; bh=fh["boxes"][fh["inst"].index(inst)]
                M.append(invert_se2(se2_matrix(torch.tensor(bh[0]),torch.tensor(bh[1]),torch.tensor(bh[2])))
                         @ se2_matrix(torch.tensor(b0[0]),torch.tensor(b0[1]),torch.tensor(b0[2])))
                e.append(float(np.linalg.norm(bh[:2]-b0[:2])))
            else: M.append(torch.eye(3,dtype=torch.float64)); e.append(0.)
        Ts[o]=torch.stack(M).to(dev); ed[o]=torch.tensor(e)
    B.append(dict(N=N, tok=tok, occ_cur=occ_grid(d["U_t"]).to(dev),
                  occ_fut={o: occ_grid(d["U_future"][o]).to(dev) for o in cfg.horizon_offsets},
                  self_traj=d["self_traj"].to(dev), nt=nt.to(dev), fut_ego=d["fut_ego"].to(dev),
                  poses=d["focal_pose_t"].to(dev), rel=rel.to(dev), cls=d["class_ids"].to(dev),
                  valid=d["valid"], T=Ts, ego_d=ed, nbr=nbr))
nv=max(1,int(len(B)*0.2)); tr,va = B[:-nv], B[-nv:]
wm = AgentCentricWorldModelV2(7,HID,LOCAL_GRID[0]*LOCAL_GRID[1],3,4,(2,4,6),3,6,10,True).to(dev)
dec = ResidualFlow(HID).to(dev)
if a.no_tokpos: wm.tok_pos.data.zero_(); wm.tok_pos.requires_grad_(False)
print(f"seed={a.seed} tok_pos={'OFF' if a.no_tokpos else 'ON'} | {len(B)} scenes ({time.time()-t0:.0f}s) train {len(tr)} val {len(va)}", flush=True)
opt = torch.optim.Adam(list(wm.parameters())+list(dec.parameters()), lr=1e-3)
for ep in range(a.epochs):
    wm.train(); dec.train()
    for b in tr:
        out = wm(b["tok"], b["self_traj"], b["nt"], b["cls"], b["rel"]); loss=0.
        for o in cfg.horizon_offsets:
            v=b["valid"][o].to(dev)
            loss = loss + (dice(sample_src(b["occ_cur"],b["T"][o],dec(out[o])), b["occ_fut"][o])*v).sum()/v.sum().clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step()

wm.eval(); dec.eval(); rows=[]
with torch.no_grad():
    for si,b in enumerate(va):
        N=b["N"]; ar=torch.arange(N)
        g=torch.Generator().manual_seed(EVAL_PERM_SEED+si)
        perm=torch.randperm(N,generator=g).to(dev)
        out = wm(b["tok"], b["self_traj"], b["nt"], b["cls"], b["rel"])
        nts = neighbor_traj_from(b["fut_ego"][perm], b["poses"]); nts[ar,ar]=b["nt"][ar,ar]
        out_s = wm(b["tok"], b["self_traj"], nts, b["cls"], b["rel"])
        ntz = torch.zeros_like(b["nt"]); ntz[ar,ar]=b["nt"][ar,ar]
        out_z = wm(b["tok"], b["self_traj"], ntz, b["cls"], b["rel"])
        for o in cfg.horizon_offsets:
            vm=b["valid"][o].to(dev)>0; tgt=b["occ_fut"][o]
            # RAW outputs kept alongside thresholded IoU: a zero IoU-difference can mean
            # either (a) the trajectory pathway is truly ignored (raw flow identical) or
            # (b) it responds but the response never changes the thresholded occupancy.
            fc, fs, fz = dec(out[o]), dec(out_s[o]), dec(out_z[o])
            sw = sample_src(b["occ_cur"],b["T"][o])
            sc = sample_src(b["occ_cur"],b["T"][o],fc)
            ss = sample_src(b["occ_cur"],b["T"][o],fs)
            sz = sample_src(b["occ_cur"],b["T"][o],fz)
            iw=iou((sw>0.5).float(),tgt); ic=iou((sc>0.5).float(),tgt)
            isf=iou((ss>0.5).float(),tgt); iz=iou((sz>0.5).float(),tgt)
            fmag  = fc.abs().mean(dim=(1,2,3))            # |F_correct|  (0 => collapsed to warp)
            fdiff = (fc-fs).abs().mean(dim=(1,2,3))       # |F_correct - F_shuffled|
            fdz   = (fc-fz).abs().mean(dim=(1,2,3))       # |F_correct - F_removed|
            sdiff = (sc-ss).abs().mean(dim=(1,2))         # |soft_correct - soft_shuffled|
            for i in range(N):
                if not vm[i]: continue
                rows.append((si,i,o,iw[i].item(),ic[i].item(),isf[i].item(),iz[i].item(),
                             b["ego_d"][o][i].item(), b["nbr"][i].item(),
                             fmag[i].item(), fdiff[i].item(), fdz[i].item(), sdiff[i].item()))
r=np.array(rows,dtype=np.float64)
np.savez(a.out, scene=r[:,0],actor=r[:,1],hor=r[:,2],warp=r[:,3],correct=r[:,4],
         shuf=r[:,5],rm=r[:,6],ego=r[:,7],nbr=r[:,8],
         flow_mag=r[:,9], flow_diff_shuf=r[:,10], flow_diff_rm=r[:,11], soft_diff_shuf=r[:,12],
         tokpos=np.array([0 if a.no_tokpos else 1]), seed=np.array([a.seed]))
torch.save({'wm': wm.state_dict(), 'dec': dec.state_dict()},
           a.out.replace('.npz', '_ckpt.pth'))   # so diagnostics can rerun without retraining
print(f"saved {len(r)} per-sample records -> {a.out}", flush=True)
