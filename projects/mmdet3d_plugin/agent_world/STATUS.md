# Agent-Centric BEV World Model — status & resume notes

Base repo: fork of `BraveGroup/LAW`. All new code lives under
`projects/mmdet3d_plugin/agent_world/`, implementing
`shared_agent_centric_bev_world_model_design.md` in the design's Section 23
priority order.

## Environment (this server)
- nuScenes: `/data/datasets/nuscenes`, symlinked to `data/nuscenes`.
- Conda env **`GaussianLSS`** (torch 2.1.0+cu121, nuscenes-devkit, cv2, shapely).
  The oracle path needs no mmdet/mmdet3d; `ssr` (torch 1.9.1 + mmcv 1.4.0 +
  mmdet3d 0.17.1) is the env for the eventual VAD/LAW wiring.
- `agent_world` is now a **standalone importable package**: modules import
  `agent_world.X` and insert `projects/mmdet3d_plugin` on `sys.path`, so nothing
  drags in `projects/mmdet3d_plugin/__init__.py` (which needs the full mmdet
  stack). Run any script directly with the env's python.

## v2/v6 pipeline (current)

| stage | module | state |
|---|---|---|
| cache builder (raw devkit, official splits) | `oracle_builder_v2.py` | ✅ 11408 train keyframes / 700 scenes, 2437 val / 150 scenes |
| BEV rasterizer (8ch, anti-aliased, static separated) | `rasterizer_v2.py` | ✅ |
| scene → tensors (+ dense GT residual flow) | `oracle_dataset_v2.py` | ✅ 64 ms/scene |
| world model (shared transition + class adapter) | `world_model_v3.py` | ✅ |
| training / ablation driver | `train_v6.py`, `run_v6_arms.sh` | ✅ |
| re-evaluation + cross-arm stats | `eval_v6.py` | ✅ |
| coordinate validation on real data | `tests/test_oracle_v2.py` | ✅ 10/10 |
| Q3 joint-global controlled baseline | `train_v6.py --frame global` | ✅ 0.545 < 0.605 |
| Stage 3 — motion predictor + scheduled conditioning | `motion_v6.py`, `train_motion_v6.py`, `run_stage3.sh` | ✅ see STAGE34_REPORT.md |
| Stage 4 — future-aware ego refiner (oracle) | `refiner_v6.py`, `run_stage4.sh` | ✅ negative for imitation-refine; positive for scoring |
| open-loop candidate scoring (GT + deployment cond.) | `openloop_v6.py` | ✅ AUC 0.81–0.83 vs static 0.74 |
| Stage 5 — LAW baseline reproduced on THIS server | `work_dirs/agentwm/stage5/law_eval_1gpu.log` | ✅ L2 0.283/0.579/0.989 (paper 0.28/0.58/0.99) |
| Stage 5 — VAD-tiny extraction (upstream-equivalent) | `extract_vad_feats.py` | ✅ ego plans match upstream, mean err 4 cm |
| Stage 5 — WM on VAD BEV + selection planner | `plan_s5.py` | ⚠ see "Stage-5c corrections" |
| **Criterion 29.4 gate (ST-P3 metric, GT perception + LAW prior)** | `work_dirs/agentwm/stage5/GATE_29_4_REPORT.md` | △ direction passes (collisions -45% rel. vs prior, static does nothing), underpowered (12 colliding held-out samples); **trajectory conditioning significantly HURTS candidate ranking** (-0.036 AUC) |

### Stage-5c corrections (2026-08-03) — READ BEFORE TRUSTING ANY STAGE-5 NUMBER
An adversarial audit of `plan_s5.py` (4 independent lenses, numerically verified)
plus a window-coverage analysis turned up four defects, each of which alone was
enough to make the criterion-29.4 gate untestable. All are fixed in code; the
*measurements* they invalidate are listed so nothing gets re-trusted by accident.

1. **90-degree frame mix (critical).** nuScenes mounts LIDAR_TOP rotated ~-90 deg,
   so `gt_ego_fut_trajs`, VAD's `ego_fut_preds` and the ST-P3 metric all live in a
   frame where FORWARD IS +y. `candidate_fan` (and the whole `agent_world` stack:
   crops, footprint, `cand_bc`, `Wc`) is x-forward. `plan_s5` concatenated the two
   families with no rotation. Measured: a straight fan candidate scored **13.87 m**
   L2 where the truth is **1.03 m**; the VAD plans were fed to the world model as
   an ego strafing sideways. Fixed by assembling candidates in the actor frame and
   rotating to LIDAR only at the metric boundary (`cand_lidar`).
2. **The prediction window was too small to test the gate at all.** The symmetric
   stage-5 target window reaches 11.75 m ahead; the benchmark scores a 3 s plan
   over which the ego covers a median 16.6 m (p90 29.3 m), so only **35.7%** of
   plans end inside it. With the ego's late footprint outside the imagined world,
   *no* cost model could rank candidates — the GT-FUTURE ceiling itself scored
   0.55 AUC (chance). `stage5_cfg_fwd` shifts the same canonical crop forward
   (target 23.75 m, 74.7% coverage) inside VAD's support; `--window fwd`.
   After the frame fix the GT ceiling recovers to **0.834** AUC.
3. **VAD-base was extracted at VAD-TINY's image scale.** `VAD_base_e2e.py` (and the
   checkpoint's own stored config) use `scales=[0.8]`; `extract_vad_feats.py`
   hard-coded `SCALE = 0.4`. Every base BEV feature, detection, forecast and ego
   plan in `vad_base_{train,val}` therefore came from the base checkpoint fed
   half-resolution images. The extractor now reads the scale from the config and
   supports `--shard i/n` (by scene, because the BEV stream is temporal);
   `run_extract_b08.sh` re-dumps into `vad_b08_*`. **The base-feature rows of the
   Stage-5 perception ladder are retracted pending re-measurement.**
4. **The metric's GT set and footprint were both wrong.** The test pipeline applies
   `CustomObjectRangeFilter` + `CustomObjectNameFilter` before the metric sees the
   annotations — they drop **52%** of `valid_flag` boxes, so collision rates
   (including the VAD baseline everything is compared against) were inflated. And
   the cost protected a box centred on `EGO_BOX_DX = 1.40` (the rear-axle offset)
   while the plans track the LIDAR origin, which is only **0.435 m** behind the box
   centre — a ~0.97 m displacement of the protected footprint. Both fixed.

5. **VAD's perception is degenerate in this environment — for BOTH checkpoints, at
   BOTH image scales.** Re-extracting base at 0.8 did not improve matters, which
   prompted a direct detection-vs-GT check (400 val keyframes, Hungarian matching
   against the pipeline-filtered GT set):

   | detections used | recall @2 m |
   |---|---|
   | score > 0.3 (~8/frame) | 0.078 |
   | top-10 by score | 0.096 |
   | ALL (~77/frame, thr 0) | 0.362 (@5 m: 0.710) |

   77 detections/frame against 11.7 GT/frame means ~3 detections land within 5 m of
   any given GT box **by chance alone**, so even the 0.71 figure is near chance, and
   the highest-scoring detections being no better than the rest points at the head,
   not at localisation noise. No coordinate transform rescues it: identity (0.078)
   beats every rotation, reflection, axis swap and the full lidar<->ego transform,
   so this is not a frame bug. Our extractor reproduces a clean upstream clone to
   4 cm on ego plans, so the fault is upstream of us — environment (mmcv 1.4.0
   custom ops) or a checkpoint/config mismatch — not the extraction.

   **Consequence for the reported F5 ("perception cost ~= 0.003-0.026 IoU"):
   RETRACTED as stated.** Those arms trained with `--occ-source gt`, i.e. the
   analytic-warp SOURCE was the GT raster and the learned features only had to
   supply a residual, so a near-zero gap was reachable while the features
   contributed almost nothing. The honest measure is the same arms' `iou_dec`
   (occupancy decoded from features ALONE, which is also the path the planner
   uses): **0.310 / 0.316 on VAD features vs 0.481 with perfect GT-raster input**
   — a large perception penalty, entirely consistent with the recall table above.
   The `notraj` floor (0.366 ~= analytic warp 0.367) says the same thing.

   Criterion 29.4 therefore cannot be closed against published planning baselines
   on this backbone: a selection planner built on it would be measuring a broken
   perception stack. The gate is being run instead on the perfect-perception arm
   (`s5c_gtraster`), which answers the design's actual question — is the imagined
   future useful for choosing between candidate plans — with perception held out
   as the separate, already-quantified variable.

Method fixes from the same audit, now in `plan_s5.py`: costs are normalised by
IN-WINDOW footprint mass (out-of-window is unknown, not free) and the planner
ABSTAINS on candidates whose 3 s pose leaves the window; candidate labels use the
metric's own gt-collide step mask; the GT ceiling runs through the same weighting
and feasibility mask as the learned costs (`gtfull` keeps the unrestricted
oracle); only the COMMANDED VAD plan competes (upstream never switches command);
the vocabulary is now perturbations *around* the prior (speed scalings x lateral
offsets) plus the fan, which cut the candidate L2 floor from 8.5 m to 2.3 m among
judgeable candidates; thresholds are locked on a scene-disjoint calibration half
and reported on the held-out half with paired scene-cluster bootstrap CIs.

### Stage-4 refiner results are CONTAMINATED by a padding-mask bug (found 2026-08-04)
`EgoRefinerV6` builds its memory blockwise -- `[A trajectory tokens][A*Hh world-model
tokens]` -- but masked it with `actor_mask.repeat_interleave(mem_len // A)`, which
describes an actor-INTERLEAVED layout. The two only agree when there are no WM
tokens, so the `traj` arm was masked correctly and every `wm` arm was not:
measured on the oracle pkls, ~25% of samples are actor-padded, 4.9% of val samples
saw ZERO world-model tokens, 4.1% of real WM tokens were silently dropped, and the
wm arms attended ~1 padding trajectory token per sample that the traj arm never
saw. The Stage-4 conclusion "future-aware refinement gains nothing" was therefore
measured on a handicapped wm arm and must be re-run before it is trusted. Fixed:
`kpm = ~cat([am, am.repeat_interleave(Hh)])`.

### The conditioning paradox at the planner (2026-08-03, the headline result)
`GATE_29_4_REPORT.md`. On the standard ST-P3 metric with perception held at GT and
LAW's plan as the imitation prior, the world model's imagined occupancy is a
genuinely useful selection cost: collisions 0.165% -> 0.096% (relative -42%) at
unchanged L2, while the frozen-world control achieves nothing (-0.005%, CI spans
zero) -- and the WM recovers 75-85% of the GT-future ceiling's reduction. But the
held-out half contains only 12 colliding samples, so every CI including the
ORACLE's includes zero: the limit is event count, not sample count.

The result that matters more is the ablation. Removing trajectory conditioning
(`s5c_gt_notraj`, identical everything else) LOWERS prediction quality a lot
(IoU 0.499 -> 0.374) but RAISES candidate-ranking AUC (0.787 -> 0.822); paired
scene bootstrap on the conditioned-minus-notraj difference is -0.036
[-0.062, -0.011] over 139 scenes, i.e. conditioning significantly hurts.
Mechanism, measured: conditioned on the ego's candidate, the model assigns
truly-colliding candidates a LOWER cost (0.0891 vs 0.0974 for notraj) and shrinks
the colliding-vs-safe separation. Trained only on real futures -- in which nobody
ever hit the ego -- it reproduces "whatever the ego does, others yield", so danger
dissolves inside the imagination. Any future use of conditioning for planning
needs the ego row suppressed (conditioning dropout / counterfactual augmentation)
or data that actually contains near-collisions.

### Stage-5 wiring notes (hard-won, do not rediscover)
- The fork's dataset emits LAW's 2-frame queue and `union2one` REPLACES absolute
  can_bus with frame deltas; upstream `VAD.forward_test` needs absolutes. Feeding
  fork batches to the fork's own (upstream-identical) VAD silently double-deltas
  ego motion. `extract_vad_feats.py` therefore rebuilds samples from the VAD pkl
  directly (imgs 0.4x + pad 32 + ImageNet norm, upstream lidar2img, absolute
  can_bus) and streams prev_bev manually. Validated against a clean upstream
  clone on 120 identical frames: mean |Δ ego plan| = 0.04 m.
- **VAD's perception window is only 30 m (lat) x 60 m (long)** (pc_range
  ±15/±30, BOTH tiny and base), anisotropic BEV cells 0.3 x 0.6 m. Focal-actor
  selection and WM crop sizes must respect this support (validity masks); the
  oracle's 96x32 m input window does not transfer as-is.
- LAW single-GPU eval works; the 4-GPU dist_test on this server deadlocks before
  the first batch (NCCL busy-wait) — use `--launcher none`.
- ssr env: `pip install ipdb einops similaritymeasures rich termcolor` +
  `mmengine==0.10.4 --no-deps` was required (documented in the old env notes).
- **The released VAD-TINY checkpoint is bad; VAD-BASE is fine.** Full-val through
  the untouched upstream repo in this env: tiny plan L2 1.55/2.61/3.73 (published
  0.46/0.76/1.12) with degenerate detections — while BASE on the same protocol
  gives 0.59/0.96/1.40 on the hard first scenes (consistent with its README) and
  recall 0.44@thr0.05. Verified NOT to be our env/pkl/code: kernels checked vs CPU
  reference, pkl GT checked vs devkit, extraction checked vs upstream clone.
  => Stage 5 uses VAD-BASE features (score calibration is lower: use thr ~0.1;
  BEV 200x200 avg-pooled to 100x100 at dump). The tiny-feature arms are kept as a
  weak-perception ablation only.
- mmdet3d-0.17 box yaw convention (`stored = -geometric - pi/2`, converter line
  345) and the VAD BEV grid orientation (row = y in [-30,30], col = x in
  [-15,15], no flips) are both encoded in `stage5_data.py` and verified
  empirically (det-position feature elevation; pkl-GT-through-det-path IoU 0.78).

### Measured headroom (this is the quantity the experiment can move)
On real val scenes, occupancy IoU of the focal actor's local future world:

| predictor | IoU |
|---|---|
| static copy (design 19.4) | 0.206 |
| analytic warp by the focal's own ego-motion | 0.354 |
| **ground-truth residual flow (ceiling of this parameterisation)** | **0.581** |

The 0.354 → 0.581 band is attributable *only* to other actors' motion, which —
because the model sees a single time step — is knowable only from the
conditioning trajectories. That is the design's Q2/Q6 question made measurable.
Coverage caveat: the focal set carries trajectories for **64%** of dynamic target
mass (**74%** of *moving* mass); the rest is an irreducible noise floor and is
reported separately (`epeuncond_*`).

## ⚠️ Previously reported results that are now RETRACTED

An independent audit (45 agents, 33 confirmed findings) plus direct inspection
invalidated the v1 conclusions that this file used to list as settled:

1. **"agent-centric canonicalization > joint-global (Q3): 0.907 vs 0.985" — RETRACTED.**
   `run_oracle.py` trains the global arm on ≤8 of 100 patches (`pos_to_patch_index`,
   one cell per actor) but evaluates it on 25–49 patches around a *different*
   centre; it trains without the dynamic weighting it is graded with; its
   validity mask is a silent no-op because `awm_loss` broadcasts a 2-D mask; and
   it is conditioned on agent-centric trajectories with no heading. The two arms
   are also normalised by different static baselines over regions of different
   size, orientation and frame. Nothing about that comparison is controlled.
2. **"v1 world model was gradient-starved; v2 restores gradient flow" — partly wrong.**
   `world_model_v2._Block` does `x = self.film(self.n3(x), cond)` — an assignment,
   not a residual add. With FiLM zero-initialised this is `x <- LayerNorm(x)`, so
   every block wiped the residual stream. Fixed in `world_model_v3`.
3. **"zero neighbour-trajectory effect" (run_v5) — invalid, and for more reasons
   than the dead ReLU.** Beyond the dead activation, `run_v4/v5` index a
   current-frame decoder output by *future-frame* cells; at h = 4 s the two frames
   differ by tens of metres, so the residual was being applied at the wrong place.
   The v1 AWM metric was also a *randomly initialised frozen linear projection* of
   a one-hot raster, which is neither decodable nor interpretable.
4. **v1 statistics resampled keyframes, not driving scenes.** 1200 keyframes are
   ~31 nuScenes scenes; treating ~40 near-duplicate keyframes as independent
   shrinks every CI by roughly √40. All v6 bootstraps cluster on `scene_token`.

## What v6 changes (each tied to a specific failure)

- **Ego is actor 0** with `role=ego` (design 4.1); v1 never put the ego in the
  actor set, so the shared-actor claim was untested and every crop had a hole.
- **4 s horizon** (offsets ±8) so the design's {1, 2, 4} s horizons exist, plus 1 s
  of **history** — which is also what makes velocity, and therefore actor
  selection, causal. v1 estimated velocity from frame t+1.
- **Interaction-relevance selection** (`relevance.py`, design Sec. 5) instead of
  nearest-K, with route/lane terms replaced by documented geometric proxies.
- **Official scene splits** → train/val are nuScenes-scene disjoint by construction.
- **Per-step trajectory validity masks** instead of "hold the last known pose",
  and the masks are fed to the trajectory encoder.
- **Direct actor-frame rasterization** (exact) rather than resampling a global
  raster; `tests/test_oracle_v2.py` checks CropWarp agrees (IoU 0.93) so the
  learned-BEV path stays valid.
- **Input window (96×32 m) larger than the prediction window (60×20 m)**, so the
  analytic-warp baseline is not handicapped by content entering from outside;
  the residual `unwarpable` fraction is reported.
- **Dense analytic GT residual flow** turns a vanishing-gradient warp objective
  into well-posed regression, and makes the conditioning diagnostic sharp.
- **Frame-consistent decoding**: the field is decoded in the actor frame at `t`
  and *evaluated at the analytic source* `W p'` of each target cell.
- **Space-time trajectory memory**: one memory token per (neighbour, future step),
  positionally encoded in the same metric frame as the query cells, so
  cell → actor routing is learnable rather than hoped for.
- **Health gates**: per-nonlinearity liveness + a hard "does the output move when
  the condition moves" check, before and after training.
- Loss normalises the dynamic and static regions **separately** — a single
  `1 + λ·dyn` weight still leaves >80% of gradient mass pulling the residual to
  zero, i.e. back to the static shortcut.

## Known remaining issues
- The instance-index raster is drawn at ss=1 while occupancy uses ss=4; 0.07% of
  strictly-free cells therefore carry a spurious GT residual. Quantified by
  `tests/test_oracle_v2.py`; fix is to rasterize the index map at ss=4 by
  max-coverage.
- Static map polygons are memoised on a 25 m grid at 90 m radius, so the far
  corner of a distant focal actor's *input* window can lack map context. Targets
  are dynamic-only and are unaffected. Raise `MAP_RADIUS` on the next rebuild.
- Q3 (joint-global) has no valid result yet — the v1 one is retracted, the
  controlled replacement is not built.

## Base LAW baseline (unchanged, still valid)
Official checkpoint reproduces/beats the paper (gdown id
`1lpSDtBv79SeDOOK2xwZ7vNeWXGyhcwqA`, meta epoch 12), 6000 val samples:

| | L2 1s/2s/3s (avg) | Col% (avg) |
|---|---|---|
| paper README | 0.28/0.58/0.99 (0.617) | 0.21 |
| official ckpt | 0.240/0.491/0.839 (**0.523**) | **0.180** |
| self-trained 2-GPU epoch_11 | 0.300/0.583/0.953 (0.612) | 0.310 |

Use the official ckpt; self-training on 2 GPUs (batch 8→2, lr unchanged) was worse.

## Leak lessons carried from `minjai345/realworldmodel`
- `fix_detach_wm_waypoint`: detach the trajectory fed to the WM once it comes from
  a motion head, else the reconstruction loss trains the planner to emit
  easy-to-predict trajectories → `detach_traj_cond` flag in `world_model_v3`.
- `fix_debias_extrinsic` / `lidar2img_clean`: sensor2lidar rebuilt across the 36 ms
  lidar↔cam gap leaks ego velocity into the pos-embed. Port for the VAD wiring.
- `BranchGradNormHook`: per-branch grad-norm logging — the v6 gates cover the same
  ground for the decoder.

### FM (v7) debugging note — timestep-shift convention
First FM run converged in training loss yet sampled pure noise with
joint==ego==none conditioning invariance. Cause: the SD3-style shift
`a*t/(1+(a-1)t)` assumes t=1=NOISE; our interpolation has noise at tau=0, so the
shift concentrated training at the DATA end and Euler sampling started in an
untrained regime. Fixed by using the inverse map (`fm_wm_v7.fm_timestep_shift`).
Symptom signature for the future: "loss converges + samples are noise +
conditioning has zero effect" = check the tau convention first. Broken-run
artifacts preserved under work_dirs/agentwm/stage5/fm_*_v1shift.
