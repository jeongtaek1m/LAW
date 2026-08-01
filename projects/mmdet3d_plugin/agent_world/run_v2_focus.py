"""Focused rebalance: v2 arch (fixes gradient flow) with no / light ranking, more
epochs, to get BOTH criteria -- correct < static (accuracy) AND correct < shuffled
(uses trajectory). Overrides RANK_LAMBDA at runtime (no source edit needed)."""
import argparse, pickle, time
import torch
import projects.mmdet3d_plugin.agent_world.run_oracle_v2 as R
from projects.mmdet3d_plugin.agent_world.oracle_dataset import BevCfg
from projects.mmdet3d_plugin.agent_world.global_world_model import GlobalPatchTeacher
from projects.mmdet3d_plugin.agent_world.run_oracle import HID, LOCAL_GRID, mean
from projects.mmdet3d_plugin.agent_world.diagnose_oracle import precompute

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="data/agent_world_oracle/cache_train.pkl")
ap.add_argument("--epochs", type=int, default=70)
ap.add_argument("--device", default="cuda:0")
args = ap.parse_args()
device = args.device if torch.cuda.is_available() else "cpu"
cfg = BevCfg()
scenes = pickle.load(open(args.cache, "rb"))["scenes"]
torch.manual_seed(0)
teacher = GlobalPatchTeacher(7, HID, cfg.local_hw, LOCAL_GRID).to(device)
t0 = time.time()
bundles = precompute(scenes, cfg, teacher, device)
n_val = max(1, int(len(bundles) * 0.2))
train_b, val_b = bundles[:-n_val], bundles[-n_val:]
print(f"precomputed {len(bundles)} ({time.time()-t0:.0f}s); train {len(train_b)} val {len(val_b)}", flush=True)

configs = [
    ("static-copy",           None, False, 0.0),
    ("v2 region, no-rank",    "v2", False, 0.0),
    ("v2 region + rank0.1",   "v2", True,  0.1),
    ("v2 region + rank0.3",   "v2", True,  0.3),
]
rows = []
for name, arch, rk, lam in configs:
    if arch is None:
        ps = R.eval_variant(None, val_b, cfg, device)
    else:
        R.RANK_LAMBDA = lam
        print(f"[train] {name} (epochs={args.epochs}, lambda={lam}) ...", flush=True)
        m = R.train_variant(train_b, cfg, device, args.epochs, arch, region_loss=True, ranking=rk)
        ps = R.eval_variant(m, val_b, cfg, device)
    rows.append((name, ps))

print("\n" + "="*94)
print("V2 REBALANCE (dynamic region; mean [95% CI]; lower=better). Want correct < static AND < shuffled")
print("="*94)
print(f"{'variant':<22}{'All':>9}{'Dyn correct':>16}{'Dyn shuffled':>16}{'Dyn removed':>14}{'S_traj':>8}")
static_dyn = None
for name, ps in rows:
    a,_,_ = R.boot_ci(ps["all"]); c,cl,ch = R.boot_ci(ps["dyn_c"])
    s,sl,sh = R.boot_ci(ps["dyn_s"]); z,_,_ = R.boot_ci(ps["dyn_z"]); st = mean(ps["s_traj"])
    if name == "static-copy": static_dyn = c
    flag = ""
    if name != "static-copy":
        beats_static = c < static_dyn
        uses_traj = c < s
        flag = f"  [{'STATIC✓' if beats_static else 'static✗'} {'SHUF✓' if uses_traj else 'shuf✗'}]"
    print(f"{name:<22}{a:>9.4f}{c:>9.4f}[{cl:.3f},{ch:.3f}]{s:>8.4f}[{sl:.3f},{sh:.3f}]{z:>8.4f}{st:>8.3f}{flag}")
print("="*94)
