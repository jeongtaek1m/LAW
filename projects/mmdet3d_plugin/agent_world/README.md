# Agent-Centric BEV World Model

Incremental implementation of `shared_agent_centric_bev_world_model_design.md`
on top of the LAW / VAD codebase, built in the Section 23 priority order.

## Status

| Design item | Where | State |
|---|---|---|
| **Priority 1** — coordinate geometry (Sec 7, 8, 30 checklist) | `geometry.py` | ✅ implemented, 8/8 unit tests |
| **Priority 2 (module)** — shared interaction backbone + class adapter + residual multi-horizon heads (Sec 9) | `world_model.py` | ✅ implemented, synthetic validation passing |
| AWM feature loss + dynamic weighting (Sec 12.5–12.6) | `world_model.py:awm_loss` | ✅ implemented |
| **Priority 2 (real data)** — GT-raster oracle on nuScenes (real future boxes, instance-matched) | `oracle_builder.py`, `oracle_dataset.py`, `rasterizer.py`, `global_world_model.py`, `run_oracle.py` | ✅ built, coordinate-validated, experiment runs |
| Priority 3 — scheduled predicted-trajectory conditioning | — | later |
| Priority 4 — class-conditioned vs shared/separate ablation | — | later |
| Priority 5 — future-aware ego refiner into the planner | — | later |

## What is validated

`tests/test_geometry.py` (pure geometry, no data/GPU):
- SE(2) inverse and ego↔agent point round-trips
- actor maps to its own local origin; heading canonicalization (forward→+x, left→+y)
- metric↔BEV-pixel round-trip and corners
- CropWarp affine corners map **exactly** to `R(ψ)·corner + t`
- end-to-end blob tracked through `grid_sample` to ~2 px
- pairwise relation features: relative position, inverse-TTC sign, frame invariance

`tests/test_world_model_synthetic.py` (action-conditioned toy world, CPU ~10 s) —
the design's Minimum Success Criteria 1 & 2 (Sec 29):
- **Error_model < Error_static-copy** — learns action-conditioned dynamics
- **Error_correct < Error_shuffled** — actually uses the trajectory condition
  (and shuffled > static, i.e. a *wrong* action is worse than no motion — Sec 19.2)

Run:
```bash
conda run -n vad python projects/mmdet3d_plugin/agent_world/tests/test_geometry.py
conda run -n vad python projects/mmdet3d_plugin/agent_world/tests/test_world_model_synthetic.py
```

## GT-raster oracle validation (Priority 2, real nuScenes)

Purpose: isolated test that the agent-centric shared world model is valid on real
data — NOT final E2E performance. Pipeline:

1. `oracle_builder.py` — uses the raw nuScenes devkit (not the VAD pkl deltas) to
   extract, per keyframe, the REAL current + future box annotations matched across
   time by `instance_token`, ego poses, focal top-K selection, and static map
   polygons. Caches a subset (global frame).
2. `oracle_dataset.py` — rasterizes the full current scene (agents + map) in ego(t)
   and the full FUTURE scene in ego(t+h), crops per-focal canonical local latents,
   builds `U*_{i,t+h}` in the focal's FUTURE frame (design 10.2), and trajectories
   `τ_j^(i)` of every actor in every focal frame. Coordinate-validated by
   `tests/test_oracle_sanity.py` (focal centred 0.2px in current & future crops;
   trajectories match real global displacement to 0.000 m).
3. `run_oracle.py` — trains the WM against frozen-teacher future tokens and runs the
   four comparisons: (1) learned vs static-copy, (2) correct vs shuffled/removed
   trajectory, (3) joint-global vs agent-centric-local, (4) fully-shared vs
   class-adapter. Uses dynamic-region weighting (12.6); the shuffle is the faithful
   `τ_i ← τ_{π(i)}`. To isolate trajectory-conditioning, relation features carry
   static geometry only (velocity zeroed) so future motion comes solely from the GT
   trajectories.

Run:
```bash
python projects/mmdet3d_plugin/agent_world/oracle_builder.py --num-samples 700 --stride 5 \
    --out data/agent_world_oracle/cache_train.pkl
python projects/mmdet3d_plugin/agent_world/tests/test_oracle_sanity.py
CUDA_VISIBLE_DEVICES=2 python projects/mmdet3d_plugin/agent_world/run_oracle.py \
    --cache data/agent_world_oracle/cache_train.pkl --epochs 50 --device cuda:0
```

## Trajectory-conditioning failure & fix (comp 2)

The first full oracle run beat static-copy (+9.3%) but **ignored the trajectory**
(correct == shuffled == removed). `diagnose_oracle.py` (Exp A) found the root cause:
`S_traj = ||û_correct − û_shuffled|| = 0` and **zero gradient to the backbone /
interaction / traj_encoder** — the zero-init residual head plus the static-copy
shortcut (dynamic tokens are only ~12% of the crop) let the model settle at
`out ≈ U_t`, so the conditioning pathway never trained. This is an
optimization/architecture failure, not merely an objective mismatch.

Fixes (`run_oracle_v2.py` ablation, `world_model_v2.py`):
- **B — region-factored loss**: weight the loss by region (focal excluded,
  map/background downweighted, dynamic ×1) so the static shortcut stops paying off.
- **C — correct-vs-shuffled ranking loss** `max(0, m + d⁺ − d⁻)` on the dynamic
  region: injects trajectory-dependent gradient. Removed/shuffled are used ONLY as
  negative conditions here — never as positive training targets (that would teach
  trajectory-invariance).
- **D — strong injection** (`AgentCentricWorldModelV2`): actor-wise trajectory
  memory tokens (no pooling) with per-block cross-attention + FiLM, so the
  trajectory is hard to ignore.

Smoke test (34 scenes): B alone insufficient; **C makes correct < shuffled**
(S_traj 0.003→0.35); **D amplifies** it (S_traj→0.45). Full-cache ablation with
bootstrap CIs is the definitive check.

## Key architectural finding (read before real-data wiring)

The shipped LAW config (`projects/configs/law/default.py`) is the **perception-free**
variant: its world model operates on 36 latent *view-query* tokens and it builds
**no dense BEV and no agent queries**. The design's agent-centric WM fundamentally
needs a dense BEV `B_t` and per-actor poses to crop around. Two ways to supply them,
both already available in this repo:

1. **GT-raster oracle BEV** (recommended first — design Stage 2 / Priority 2).
   Rasterize GT boxes (`gt_bboxes_3d`, `gt_labels_3d`) into a multi-channel BEV,
   crop-warp per-actor local BEVs with `geometry.crop_warp_local_bev`, and supervise
   the WM against future GT-raster crops built from `gt_attr_labels` futures. This
   isolates world-model learning from perception error, exactly as the design intends.
2. **VAD learned BEV**. The `VAD` base class LAW inherits provides
   `VADPerceptionTransformer` + `VADHead` (BEV encoder, agent/map/motion queries).
   Heavier integration; mixes in perception error; switches the baseline away from
   perception-free LAW. This is the eventual "full model" path (design Stage 5).

The modules here are **BEV-source-agnostic** — `world_model.py` consumes local BEV
tensors / tokens, so either source plugs in without changing the transition model.

## Real-data GT format (confirmed from `VADCustomNuScenesDataset`)

- `gt_bboxes_3d.tensor`: `(N, 9)` = `[x, y, z, l, w, h, yaw, vx, vy]`
- `gt_labels_3d`: `(N,)` nuScenes 10-class ids (car/truck/pedestrian dominate)
- `gt_attr_labels`: `(N, 34)` = `[fut_trajs(6·2), fut_masks(6), fut_goal(1),
  lcf_feat(9: x,y,yaw,vx,vy,w,l,h,type), fut_yaw(6)]`; **fut_ts = 6** (3 s @ 0.5 s).
  Agent futures are per-step displacement deltas → `cumsum` for positions.
- WM horizons adapt to `{1, 2, 3} s` (steps 2/4/6) given the 3 s data limit
  (design's `{1,2,4} s` assumes a longer horizon).
