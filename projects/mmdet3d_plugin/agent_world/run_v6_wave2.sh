#!/usr/bin/env bash
# Wave 2: the arms that need a free GPU after wave 1 (run_v6_arms.sh).
#
#   jointglobal  design Q3 / A2 -- ONE ego-centric world for the scene, conditioned
#                on the same joint trajectories, scored on the same per-actor targets
#                with the same analytic-warp baseline. This is the controlled
#                replacement for the retracted v1 "0.907 vs 0.985" comparison.
#   notraj       design 18.8 floor -- no self and no neighbour trajectory at all.
#                Bounds how much of the gain is trajectory conditioning rather than
#                appearance + capacity.
#   full_s1 /    second seed for the two arms that carry the headline Q2 claim, so
#   selftraj_s1  it is not a single-seed result.
set -u
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
SCRIPT=projects/mmdet3d_plugin/agent_world/train_v6.py
EPOCHS=${EPOCHS:-30}
BATCH=${BATCH:-16}
WORKERS=${WORKERS:-12}
LR=${LR:-4e-4}
ROOT=${ROOT:-work_dirs/agentwm/v6}
COMMON="--train data/agent_world_oracle/v2_train.pkl --val data/agent_world_oracle/v2_val.pkl \
 --epochs $EPOCHS --batch $BATCH --workers $WORKERS --lr $LR --eval-every 5 --limit-val 900"

mkdir -p "$ROOT"
launch () {
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> $tag"
  nohup $PY $SCRIPT $COMMON --device "cuda:$gpu" --tag "$tag" \
      --out "$ROOT/$tag" "$@" > "$ROOT/$tag.log" 2>&1 &
}

launch 0 jointglobal --frame global
launch 1 notraj      --no-neighbor-traj --no-self-traj
launch 2 full_s1     --seed 1
launch 3 selftraj_s1 --no-neighbor-traj --seed 1
wait
