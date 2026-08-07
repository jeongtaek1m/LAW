#!/usr/bin/env bash
# Wave 3: the sharing ablation (design 18.2, A3 vs A4) + second seeds.
#
#   sep_class    independent full-sized transition per CLASS (veh/ped/cyc).
#                3x transition params vs the shared arm -- if shared still wins,
#                the sharing claim survives the capacity confound.
#   sep_role     independent transition for ego vs surrounding (the design's
#                "separate ego WM and agent WM" line).
#   noadapter_s1 second seed -> Q4's three-way (shared / +adapter / separate)
#                is not single-seed.
#   relvel_s1    second seed for the constant-velocity hard case.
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

launch 0 sep_class    --separate class
launch 1 sep_role     --separate role
launch 2 noadapter_s1 --no-class-adapter --seed 1
launch 3 relvel_s1    --rel-velocity --seed 1
wait
