# Agent-Centric BEV World Model — status & resume notes

Snapshot for continuing on a new server. Base repo: fork of `BraveGroup/LAW`
(this repo). All new code is under `projects/mmdet3d_plugin/agent_world/`.

## Environment (rebuild on the new server)
- conda env with the LAW stack: torch 1.9.1+cu111, mmcv-full 1.4.0, mmdet 2.14.0,
  mmseg 0.14.1, mmdet3d 0.17.1 (develop install), nuscenes-devkit 1.1.9.
  Extra pip deps the plugin needs: `ipdb einops mmengine==0.10.4(--no-deps)
  similaritymeasures rich termcolor`.
- Data: nuScenes (samples/sweeps/maps/can_bus/v1.0-trainval + VAD pkls
  `vad_nuscenes_infos_temporal_{train,val}.pkl`), symlinked to `data/nuscenes`.
- `tools/train.py` fix: force `torch.multiprocessing.set_start_method('fork', force=True)`
  at `__main__` (else dataloader `spawn` → `cannot pickle 'dict_keys'`).

## Base LAW baseline — DECIDED: load the official checkpoint, do not retrain
Official ckpt reproduces/beats the paper (gdown id `1lpSDtBv79SeDOOK2xwZ7vNeWXGyhcwqA`,
meta epoch 12). Eval, identical protocol, 6000 val samples:

| | L2 1s/2s/3s (avg) | Col% (avg) |
|---|---|---|
| paper README | 0.28/0.58/0.99 (0.617) | 0.21 |
| official ckpt | 0.240/0.491/0.839 (**0.523**) | **0.180** |
| my 2-GPU epoch_11 | 0.300/0.583/0.953 (0.612) | 0.310 |

My eval pipeline is validated (official reproduces paper). Self-training on 2 GPUs
was worse (batch 8→2, lr left at 5e-5) — not worth redoing; use the official ckpt.

## Oracle validation — what is settled vs open
Pipeline (`oracle_builder.py` → `oracle_dataset.py` → experiments) builds GT-raster
oracle scenes from REAL nuScenes annotations (future boxes instance-matched via the
devkit; full future scene + static map rasterized; cropped into the focal FUTURE
frame). Coordinate-validated (`tests/test_oracle_sanity.py`: focal 0.2px, traj = real
annotation 0.000m). Caches were built under `data/agent_world_oracle/` (regenerate
with `oracle_builder.py`).

- ✅ **agent-centric canonicalization > joint-global** (design Q3): 0.907 vs 0.985.
- ✅ **v1 world model was gradient-starved / unconditionable**; v2
  (`world_model_v2.py`: per-block trajectory cross-attn + FiLM + actor-wise tokens,
  spatial `tok_pos`) restores gradient flow.
- ⚠️ **OPEN / current blocker:** the ego-clean decisive test (`run_v5_egoclean.py`:
  analytic-warp baseline + NEIGHBOUR-ONLY shuffle + ego-bin stratification) showed
  ZERO neighbour-trajectory effect on occupancy IoU. **BUT this result is INVALID** —
  diagnosis found the flow decoder's **2nd ReLU is 100% dead** (all pre-activations
  negative → output is a constant = last-conv bias). So the measured "trajectory is
  useless" was the broken decoder blocking a live signal (WM tokens DO respond:
  `|Δtokens|`≈1.6e-3, cross-attn diff≈1.2). Earlier "correct≪shuffled S_traj≈1"
  (`run_oracle_v2.py`) was an EGO-motion confound, corrected by the ego-clean design.

## Next step (before any B안 / VAD wiring)
1. **Fix the flow decoder** (`run_v5_egoclean.py: ResidualFlow`, also `run_v3/v4`):
   ReLU→LeakyReLU/GELU; don't zero-init the whole last conv (kills upstream grad);
   log decoder activation `frac>0` during training; add a hard post-train GATE:
   "decoder output must change when the input changes" — discard the run otherwise.
2. Re-run the gated A/B: ON arm, seeds 0/1/2 first (`scripts` in this dir +
   `analyze_paired.py`), PASS only if scene-level paired bootstrap gives
   `CI95(correct−analytic_warp)>0` AND `CI95(correct−neighbour_shuffled)>0`; then
   OFF arm for `Δ_grounding`. Raw-output diffs (`flow_mag`, `flow_diff_shuf`) are
   already dumped to distinguish "ignored" vs "responds-but-useless".
3. Only if the oracle passes → **B안**: wire VAD learned BEV + agent queries + motion
   head. Port `lidar2img_clean` (ego-velocity extrinsic debias) and set
   `world_model_v2(detach_traj_cond=True)` (recon-grad leak into the motion head).

## Leak lessons carried from `minjai345/realworldmodel` (minjae)
- `fix_detach_wm_waypoint`: detach the trajectory fed to the WM (else recon loss
  trains the planner to emit easy-to-predict trajectories). → `detach_traj_cond` flag.
- `fix_debias_extrinsic` / `lidar2img_clean`: sensor2lidar rebuilt across the 36ms
  lidar↔cam gap leaks ego velocity into the pos-embed. Port wholesale for B안.
- `BranchGradNormHook`: per-branch grad-norm logging — would have caught both my
  gradient-starvation and the dead decoder live instead of post-hoc.
