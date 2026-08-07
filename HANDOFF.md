# Handoff — Agent-Centric BEV World Model (branch `agentwm`)

Written 2026-08-07 for a migration to another server. Everything here is either
verified on this machine or explicitly flagged as unverified.

---

## 1. What this project is

A fork of `BraveGroup/LAW` implementing `shared_agent_centric_bev_world_model_design.md`.

The hypothesis: instead of predicting one global ego-centric BEV forward in time,
**canonicalise the BEV into each actor's own local frame and predict all of them
with a single shared transition**, conditioned on the joint trajectories of every
actor. In a canonical frame "a car drives forward" is always the same pattern, so
the dynamics are learned once and every actor's data trains the same weights.

All code lives in `projects/mmdet3d_plugin/agent_world/`.

---

## 2. Where the project actually stands

### Validated

| Claim | Evidence |
|---|---|
| Action-conditioned dynamics are learned | trajectory shuffle/removal drops IoU 0.50 → 0.30 |
| Agent-centric beats joint-global | 0.605 vs 0.545, controlled (same targets/metric) |
| Shared transition beats per-class models | 0.605 vs 0.569 despite 3x the parameters |
| Conditioning carries the gain | `notraj` floor 0.374 == analytic warp 0.373 |
| **The imagined future is useful as a COST** | selection planner: collisions 0.165% → 0.096% (rel. −42%) at unchanged L2; the frozen-world control achieves nothing (−0.005%, CI spans 0) |

### The central negative result

**Feeding pooled world-model latents to a planner does not help — it hurts.**
Reproduced across two perception conditions and five independent seeds:

| setting | control | with world model |
|---|---|---|
| GT rasters, 60 ep, 3 seeds | col 0.295% | 0.489 / 0.504 / 0.586% |
| images, 8 ep, 2 seeds | col 0.429% | 0.576 / 0.636% |

L2 is identical in both settings (within seed noise). A **shuffled-latent control**
— same token count, same parameters, latents taken from a *different scene* — beat
the real world model (0.335 vs 0.546), so the planner is getting capacity, not
content. Meanwhile the same world model read as an occupancy cost under the swept
footprint cuts collisions 42%. **The world model is fine; the way it was wired to
the planner is not.**

Related: trajectory conditioning does not improve candidate ranking and, under
deployment-realistic predicted trajectories, significantly hurts:
notraj 0.822 vs conditioned 0.786 AUC, paired scene bootstrap −0.036
[−0.062, −0.011] over 139 scenes. Mechanism measured — conditioned on the ego's
candidate, truly-colliding candidates get a *lower* cost (0.089 vs 0.097). Trained
only on futures where nobody hit the ego, the model reproduces "others yield".

### Retracted — do not re-trust

- **All v1 results** (broken FiLM residual, frame-mismatched flow decode, invalid
  joint-global comparison, keyframe-clustered CIs). See `STATUS.md`.
- **F5 "perception cost ≈ 0"**. Those arms used `--occ-source gt`, so the warp
  source was the GT raster and learned features only had to supply a residual.
  Honest number: features-only decode 0.313 vs perfect input 0.499.
- **Stage-4 "refinement gains nothing"** — measured with a padding-mask bug that
  handicapped only the world-model arms (4.9% of val samples saw ZERO world-model
  tokens). Fixed; needs re-running before it is trusted.

---

## 3. Environment (the part that costs a day to rediscover)

Two conda envs, and **you need both**:

| env | torch | used for |
|---|---|---|
| `GaussianLSS` | 2.1.0+cu121, py3.8 | oracle/world-model path. No mmdet needed. |
| `ssr` | 1.9.1+cu111, py3.8 | anything touching LAW/VAD: mmcv 1.4.0, mmdet 2.14.0, mmdet3d 0.17.1 (from `/home/jeongtae/src/mmdetection3d`) |

`agent_world` is a **standalone importable package**: modules insert
`projects/mmdet3d_plugin` on `sys.path` and import `agent_world.X`, so nothing
drags in `projects/mmdet3d_plugin/__init__.py` (which needs the full mmdet stack).
Run scripts directly with the env's python.

**The world model now runs under BOTH torches** — that is what made true
image-input end-to-end possible (backbone and world model must share one process).
Portability fixes already applied: `_meshgrid_ij` shim (`indexing=` kwarg is torch
1.10+), `math.pi` instead of `torch.pi`, device handling in
`geometry.build_local_affine_theta`.

For anything in `ssr`, set `PYTHONPATH=<repo root>`.
For multi-GPU-visible boxes use `CUDA_VISIBLE_DEVICES=N ... --device cuda:0`:
LAW's `grid_mask` builds its mask on `cuda:0` unconditionally and will otherwise
raise a device mismatch.

### Data

```
data/nuscenes -> /data/datasets/nuscenes     (v1.0-trainval + map expansion)
/data/nuscenes -> /data/datasets/nuscenes    (the pkl stores ABSOLUTE paths under
                                              /data/nuscenes; recreate this symlink
                                              or image loading breaks)
```

---

## 4. What to copy, and what to just rebuild

Total on-disk here is ~225 GB, but **most of it is regenerable and most of it is
of no further use.**

### Copy (small, expensive or impossible to regenerate)

| path | size | note |
|---|---|---|
| the repo itself (branch `agentwm`) | — | uncommitted work — commit before migrating |
| `ckpts/LAW.pth` | 475 MB | official, reproduces the paper. **The only working backbone here.** |
| `data/agent_world_oracle/*.pkl` | 570 MB | 4 caches, ~4 min each to rebuild |
| `work_dirs/agentwm/` | 3.3 GB | all trained checkpoints, logs, per-sample metrics |

### Rebuild rather than copy

| path | size | how |
|---|---|---|
| `data/agent_world_stage5/vad_*` | **220 GB** | `extract_vad_feats.py`. **Do not copy.** VAD is broken here (§6) so these are of no use unless you fix it. |

### Optional

`ckpts/VAD_base.pth`, `ckpts/VAD_tiny.pth` (1.2 GB) — only if you intend to debug
the VAD problem.

### Rebuilding the oracle caches

```bash
P=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
# TRAINING cache: needs the full 4 s future chain (the world model's h=8 targets)
$P $AW/oracle_builder_v2.py --split train --stride 2 --out data/agent_world_oracle/v2_train.pkl
# EVALUATION cache: needs NO future frames -- the ST-P3 metric reads gt_ego_fut_trajs
# etc. straight out of the pkl -- so keep the scene tails and score the benchmark's
# full sample set
$P $AW/oracle_builder_v2.py --split val --stride 1 --min-future 0 \
    --out data/agent_world_oracle/v2_val_eval.pkl        # 6019 keyframes, 5119 scored
```

---

## 5. Code map

| file | what |
|---|---|
| `oracle_builder_v2.py` | devkit → scene cache. `--stride`, `--min-future` |
| `oracle_dataset_v2.py` | scene → tensors: crops, joint trajectories, dense GT flow, occupancy targets. `SceneCfg` holds all geometry |
| `rasterizer_v2.py` | 8-channel BEV raster (dyn/veh/ped/cyc/static/drivable/divider/pedx) |
| `world_model_v3.py` | **the model.** Shared transition, SpaceTimeMemory, flow/occ decoders, `analytic_source` / `warp_occupancy` |
| `train_v6.py` | world-model training + the ablation arms + the diagnostic suite |
| `motion_v6.py` / `train_motion_v6.py` | deterministic joint motion predictor (Stage 3) |
| `motion_mm_v8.py` / `train_motion_mm.py` | **multi-modal** joint predictor: K scene-level modes + winner-take-all (NEW, in flight) |
| `bev_lift.py` | **images → BEV** by projection + bilinear sampling (NEW) |
| `train_e2e_image.py` / `_data.py` | **true image-input E2E**: cameras → LAW backbone → lift → world model → planner (NEW) |
| `train_e2e_v7.py` | GT-perception E2E (world model + planner joint training) |
| `eval_e2e.py` | standalone re-evaluation + paired scene-cluster bootstrap |
| `plan_s5.py` | selection planner (candidate scoring), the criterion-29.4 gate |
| `extract_vad_feats.py` | VAD feature dump (pkl-direct, `--scale` from config, `--shard`) |
| `dump_law_plans.py` | LAW per-token ego plans |
| `fm_wm_v7.py` / `train_fm_v7.py` | feature-space flow-matching world model (underperformed, §6) |

Reports: `STATUS.md` (landmines), `work_dirs/agentwm/stage5/GATE_29_4_REPORT.md`,
`work_dirs/agentwm/v6/FINAL_REPORT.md`, `STAGE34_REPORT.md`, `STAGE5_REPORT.md`.

---

## 6. Landmines — read before touching anything

**1. nuScenes LIDAR is mounted rotated ~−90°, so FORWARD IS +y in the LIDAR frame.**
`gt_ego_fut_trajs`, VAD/LAW ego plans and the ST-P3 metric all live there. The
whole `agent_world` stack is x-forward. Mixing them silently scores a straight
trajectory as 13.87 m L2 when the truth is 1.03 m. Convert at the boundary only
(`plan_s5.py` does this via `cand_lidar`).

**2. The ego box centre is 1.40 m ahead of the ego origin but only 0.435 m ahead of
the LIDAR origin.** Plans track the LIDAR origin. Using the wrong offset displaces
the protected footprint by ~1 m.

**3. mmdet3d-0.17 stores box yaw as `-geometric - pi/2`** (converter line 345).

**4. The ST-P3 metric's GT set is what the TEST PIPELINE leaves behind** —
`CustomObjectRangeFilter` + `CustomObjectNameFilter` drop **52%** of `valid_flag`
boxes. Skipping them inflates every collision number including the baselines.

**5. The released VAD checkpoints are broken on this machine and the cause was not
found.** Through the upstream repo's own evaluator: **mAP 0.0000 / NDS 0.0000**,
every class AP exactly 0. Positive control: feeding devkit GT through the same
evaluator gives **mAP 0.9457**, so the harness is sound. Detections look
well-formed (32/frame, plausible sizes/scores/classes) but land in the wrong
places — recall@2 m = 0.005 in the global frame, median nearest distance 19 m.
Ruled out: the deformable-attention CUDA op (matches the pytorch reference to
1.9e-7), checkpoint loading (no missing/unexpected keys), calibration (99.6% of GT
projects into some camera, identical to a devkit-derived composition), whether the
model uses images at all (zeroing them moves boxes 30 m), the fork's converter
(identical to upstream bar comments), data paths, and a pc_range/BEV axis
transpose (detections span exactly ±14/±28 as they should).
**Consequence: use LAW as the backbone. It reproduces its paper numbers here.**

**6. The fork's dataset breaks VAD's `forward_test`** (`union2one` replaces absolute
can_bus with frame deltas). That is why `extract_vad_feats.py` rebuilds samples
from the pkl directly.

**7. LAW is not a world-model-free baseline** — it has its own view-latent world
model. Use it as a reference number, never as an ablation control.

**8. Flow matching can fail silently.** Our feature-space FM converged nicely while
producing pure noise and ignoring conditioning entirely (joint == ego == none).
Cause: timestep-shift convention direction (SD3 uses t=1=noise; ours is the
opposite). Always verify samples actually depend on the conditioning with a
conditioning-removed control.

**9. Absolute planning numbers are not comparable to published baselines** unless
the sample set matches. The benchmark averages over the 5119 `fut_valid` keyframes
of 6019. Our training cache is stride-2 and future-chain-filtered (2437) — use
`v2_val_eval.pkl` for anything that will be compared.

---

## 7. Methodology that is worth keeping

This is what caught every real bug:

**Nested baseline ladder.** The residual-flow parameterisation means the model's
output of zero reproduces the analytic warp *exactly*, so you can always report
static-copy 0.33 < analytic-warp 0.37 < model 0.50 < GT-flow ceiling 0.52 and say
"87% of the achievable headroom". Without a ladder an IoU is uninterpretable.

**Conditioning perturbations.** shuffle(id) / shuffle(displacement) / removed, with
a deterministic per-scene seed. If performance does not drop, the conditioning
claim is false.

**Scene-cluster bootstrap, never keyframe.** Keyframes are 2 Hz samples of the same
traffic; clustering on keyframes understates every CI by a large factor.

**Threshold locking on a scene-disjoint half.** Sweeping tau/lambda and reading the
best row off the table is test-set tuning.

**Capacity-matched controls.** The shuffled-latent arm (same tokens, same
parameters, content destroyed) is what revealed that the planner was getting
capacity rather than content.

**Adversarial audits before trusting a new script.** Two rounds of multi-lens code
audit found 2 critical + ~10 major defects, including the 90° frame mix and a
target-leakage bug where the regression target was bit-identical to an input
attention token.

---

## 8. In flight right now

`train_motion_mm.py` — multi-modal joint motion predictor, 8 scene-level modes,
15 epochs (~35 min), on `cuda:0`. Log: `work_dirs/agentwm/motion_mm.log`.
Watch `minADE_8` vs `meanADE`: if the spread collapses to ~0 the modes have
collapsed and the whole stochastic layer is decorative. At epoch 1 it was
0.947 vs 1.792 (spread 0.845), which is healthy.

Nothing else is running. To resume after migration, just re-launch it.

---

## 9. What to do next

**The immediate plan** (this is why the multi-modal predictor is being trained):

```
K sampled joint futures  ->  K world rollouts  ->  score candidates in ALL K  ->  CVaR
```

Three properties make this the right next step, each backed by a measurement above:

1. **The world becomes independent of the ego candidate**, which removes the
   accommodation pathology (conditioned worlds make colliding candidates look
   cheap) — and drops the cost from 65 world-model forwards per keyframe to K.
2. **Multiple worlds enable risk-aware selection.** Unconstrained argmin against a
   single world is catastrophic: collisions 6.6× the baseline (1.03% vs 0.155%),
   L2 0.62 → 2.29 m. A trust region fixed it; CVaR over sampled worlds is the
   principled version.
3. **Stochasticity lives in trajectory space, not feature space.** The feature-space
   attempt left conditioning inert. Trajectories are (A, 8, 2) and the world model
   demonstrably leans on them (0.499 vs 0.374).

**Keep the scorer unpooled** — read predicted occupancy under the swept footprint.
That path works (−42% collisions); the pooled-latent path does not (5 seeds).

**Longer term.** Reactive conditioning cannot be fixed architecturally: the
training data contains no futures in which anything hit the ego, so the model
learns that others yield. That needs interventional data — a simulator with
reactive agents, or synthesised near-collisions. Note also that an ego-free world
is correct for open-loop scoring but wrong in closed loop (the frozen-robot
problem).

**Also worth doing:** re-run Stage 4 now that the padding-mask bug is fixed.
