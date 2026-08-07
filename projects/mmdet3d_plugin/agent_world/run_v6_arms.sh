#!/usr/bin/env bash
# Launch the v6 oracle ablation arms, one per GPU (design Sec. 17-18).
#
#   full        A5-equivalent: agent-centric, joint (ego+agents) trajectory
#               conditioning, shared backbone + class-conditioned adapter.
#   selftraj    design 18.8 "self trajectory only" -- removes NEIGHBOUR plans, so
#               the delta against `full` is the value of JOINT conditioning (Q2).
#   noadapter   design A4 vs A5 -- fully shared transition, no class adapter (Q4/Q7).
#   relvel      r_ij carries history-derived relative velocity (design Sec. 8). The
#               honest hard case: a constant-velocity extrapolation is available,
#               so any remaining trajectory gain is information velocity does NOT
#               already provide.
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
launch () {  # gpu tag extra_args...
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> $tag"
  nohup $PY $SCRIPT $COMMON --device "cuda:$gpu" --tag "$tag" \
      --out "$ROOT/$tag" "$@" > "$ROOT/$tag.log" 2>&1 &
}

launch 0 full
launch 1 selftraj  --no-neighbor-traj
launch 2 noadapter --no-class-adapter
launch 3 relvel    --rel-velocity
wait
