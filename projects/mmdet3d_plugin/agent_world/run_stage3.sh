#!/usr/bin/env bash
# Stage 3 (design Sec. 13 Stage 3 / Priority 3): scheduled predicted-trajectory
# conditioning on the oracle.
#
# Phase A (GPU0): train the joint motion predictor, dump train/val predictions.
# Phase B (4 GPUs, after A):
#   gpu0  wm_sched     retrain WM with the design's p:1->0 schedule
#   gpu1  wm_predonly  retrain WM on predicted conditioning from scratch (p=0)
#   gpu2  wm_gt_swap   EVAL-ONLY: the Stage-2 `full` ckpt fed predicted
#                      trajectories zero-shot (the naive deployment)
#   gpu3  wm_sched_s1  schedule arm, second seed
# Every arm is evaluated under BOTH GT and predicted conditioning, so the
# Priority-3 "GT-to-prediction gap" table falls out directly.
set -eu
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/v6
M=$R/motion
EPOCHS=${EPOCHS:-30}
COMMON="--train data/agent_world_oracle/v2_train.pkl --val data/agent_world_oracle/v2_val.pkl \
 --epochs $EPOCHS --batch 16 --workers 12 --lr 4e-4 --eval-every 5 --limit-val 900 \
 --pred-train $M/pred_train.npz --pred-val $M/pred_val.npz"

echo "[stage3] phase A: motion predictor"
$PY $AW/train_motion_v6.py --out $M --epochs 15 --batch 16 --workers 12 \
    --device cuda:0 > $M.log 2>&1

echo "[stage3] phase B: WM arms"
launch () {
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> $tag"
  nohup $PY $AW/train_v6.py $COMMON --device "cuda:$gpu" --tag "$tag" \
      --out "$R/$tag" "$@" > "$R/$tag.log" 2>&1 &
}
launch 0 wm_sched     --traj-source sched
launch 1 wm_predonly  --traj-source pred
launch 2 wm_gt_swap   --epochs 0 --init-from $R/full/ckpt.pth
launch 3 wm_sched_s1  --traj-source sched --seed 1
wait
echo "[stage3] all arms done"
