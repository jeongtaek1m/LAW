# Shared Agent-Centric BEV World Model

Implementation of `shared_agent_centric_bev_world_model_design.md` on the LAW/VAD
codebase, built in the design's Section 23 priority order. `STATUS.md` holds the
running state, the retracted v1 claims, and the resume notes.

The package is **standalone importable** — modules put `projects/mmdet3d_plugin`
on `sys.path` and import `agent_world.*`, so nothing pulls in the full mmdet3d
plugin. Any script runs directly:

```bash
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
$PY projects/mmdet3d_plugin/agent_world/tests/test_geometry.py
```

## Layout

| file | role |
|---|---|
| `geometry.py` | Priority-1 SE(2) / CropWarp / relation-feature primitives (design 7, 8, 30) |
| `relevance.py` | interaction-relevance actor selection (design Sec. 5) |
| `rasterizer_v2.py` | 8-channel anti-aliased BEV raster; static obstacles kept out of the dynamic target |
| `oracle_builder_v2.py` | GT-raster oracle cache from the raw nuScenes devkit, official scene splits |
| `oracle_dataset_v2.py` | cache → world-model tensors, incl. the dense analytic GT residual flow |
| `world_model_v3.py` | shared transition + space-time trajectory memory + class adapter + decoders |
| `train_v6.py` | training, diagnostics, health gates, per-arm report |
| `eval_v6.py` | re-evaluate checkpoints and compare arms on identical samples |
| `run_v6_arms.sh`, `run_v6_wave2.sh` | the ablation arms, one per GPU |
| `tests/` | synthetic geometry + real-data coordinate validation |
| `*_v1 legacy*`: `oracle_builder.py`, `oracle_dataset.py`, `world_model.py`, `world_model_v2.py`, `run_oracle*.py`, `run_v2..v5*.py` | superseded; kept because `STATUS.md` retracts specific results in them |

## Pipeline

```
nuScenes devkit (official train/val scene split)
        │  oracle_builder_v2.py     ego + top-K by interaction relevance,
        ▼                           history -2..0, future +1..+8 (4 s), instance ids
   scene cache (.pkl)
        │  oracle_dataset_v2.py     rasterize DIRECTLY in each actor's canonical
        ▼                           frame; build the analytic GT residual flow
   per-actor tensors
        │  world_model_v3.py        shared transition, one set of weights for
        ▼                           ego / vehicle / pedestrian / cyclist
   {Û_i,t+h}  →  residual flow  →  warp(occupancy)  →  IoU / EPE
```

### What is predicted, and against what baseline

The model predicts a **residual displacement field on top of an analytic warp** of
the current occupancy by the focal actor's own measured ego-motion. That makes
the baselines nested and the attribution unambiguous:

| predictor | val IoU | what it knows |
|---|---|---|
| static copy (design 19.4) | 0.206 | nothing moves |
| analytic warp | 0.354 | the focal's own motion |
| **model** | *see report* | + all actors' plans τ_j^(i) |
| GT residual flow | 0.581 | everything (ceiling of this parameterisation) |

Because the input is a **single time step**, a neighbour's motion is not
observable from appearance — it can only come from the conditioning. That is what
makes the design's Sec. 19.1/19.2 diagnostics decisive here.

## Running

```bash
# 1. build the oracle caches (~4 min each)
$PY projects/mmdet3d_plugin/agent_world/oracle_builder_v2.py \
    --split train --stride 2 --out data/agent_world_oracle/v2_train.pkl
$PY projects/mmdet3d_plugin/agent_world/oracle_builder_v2.py \
    --split val   --stride 2 --out data/agent_world_oracle/v2_val.pkl

# 2. Priority-1 coordinate validation on real data (must be 10/10)
$PY projects/mmdet3d_plugin/agent_world/tests/test_oracle_v2.py

# 3. train the ablation arms, one per GPU
bash projects/mmdet3d_plugin/agent_world/run_v6_arms.sh
bash projects/mmdet3d_plugin/agent_world/run_v6_wave2.sh

# 4. one report, all arms, identical samples and perturbations
$PY projects/mmdet3d_plugin/agent_world/eval_v6.py \
    --ckpt work_dirs/agentwm/v6/*/ckpt.pth --out work_dirs/agentwm/v6/report.txt
```

## Arms

| tag | flag | design question |
|---|---|---|
| `full` | — | A5: agent-centric, joint conditioning, shared backbone + class adapter |
| `selftraj` | `--no-neighbor-traj` | Q2 / 18.8: is JOINT conditioning better than self-only? |
| `notraj` | `--no-*-traj` | 18.8 floor: how much is trajectory conditioning at all? |
| `noadapter` | `--no-class-adapter` | Q4 / A4 vs A5: fully shared vs class-conditioned dynamics |
| `relvel` | `--rel-velocity` | the hard case: r_ij carries history velocity, so constant-velocity extrapolation is already available |
| `jointglobal` | `--frame global` | Q3 / A2: one ego-centric world vs per-actor canonical worlds |
| `*_s1` | `--seed 1` | second seed for the headline arms |

## Diagnostics and gates

* `nbr-shuffled(id)` — τ_j ← τ_π(j) verbatim (design 19.2).
* `nbr-shuffled(disp)` — actor j keeps its position but gets π(j)'s displacement;
  strictly harder, since the condition is not geometrically rejectable.
* `nbr-removed` — neighbour plans zeroed (design 19.1).
  All three perturb **only neighbours**; the focal's own plan stays correct, and
  the permutation is deterministic per scene, so every arm and seed sees the same
  condition.
* Health gates run before and after training: per-nonlinearity liveness, and a
  hard "the output must move when the condition moves" check. The previous null
  result came from a decoder that failed both silently.
* Statistics are **paired differences bootstrapped over nuScenes driving scenes**,
  never over keyframes.

## Validation

`tests/test_geometry.py` (synthetic, 8/8) — SE(2) round-trips, heading
canonicalization, metric↔pixel, CropWarp affine exactness, relation features.

`tests/test_world_model_synthetic.py` — the design's Minimum Success Criteria 1–2
on a toy action-conditioned world.

`tests/test_oracle_v2.py` (real nuScenes, 10/10) — ego is actor 0 at its own
origin; every actor maps to its own origin; τ_j^(i) round-trips to the raw
annotation (1e-4 m); CropWarp of a global BEV matches the direct actor-frame
raster (IoU 0.93); GT flow beats the analytic warp by +0.227 IoU; static cells
carry zero residual; velocity is history-derived (no future leakage); per-step
trajectory masks match annotation presence; the focal's own box is excluded from
its target; train/val caches are nuScenes-scene disjoint.

## Next

Priority 3–5 of the design: scheduled predicted-trajectory conditioning, then
wiring the future-aware ego refiner into the planner. The shipped LAW config
(`projects/configs/law/default.py`) is the perception-free variant — it builds no
dense BEV and no agent queries — so the planner path needs the VAD BEV +
agent/motion heads that the `VAD` base class already provides. `world_model_v3`
is BEV-source-agnostic, so the transition itself carries over unchanged; set
`detach_traj_cond=True` there (see `STATUS.md`).
