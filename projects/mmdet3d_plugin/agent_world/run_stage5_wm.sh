#!/usr/bin/env bash
# Stage-5 WM arms: the shared agent-centric transition on the FROZEN VAD's world.
#
#   s5_full      VAD-tiny BEV features in, GT conditioning (F2: train clean),
#                GT-raster warp source for the loss.                <- the claim
#   s5_full_s1   seed 1.
#   s5_notraj    trajectory floor. NOTE: unlike the oracle, VAD's BEV is TEMPORAL
#                (prev_bev fusion), so motion IS partially visible in the input;
#                this floor measures how much, and the shuffle diagnostics carry
#                the conditioning evidence.
#   s5_gtraster  same windows/targets but perfect GT-raster inputs -- isolates
#                the perception gap (VAD features vs perfect perception).
set -u
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/stage5
EPOCHS=${EPOCHS:-30}
COMMON="--train data/agent_world_oracle/v2_train.pkl --val data/agent_world_oracle/v2_val.pkl \
 --epochs $EPOCHS --batch 16 --workers 12 --lr 4e-4 --eval-every 5 --limit-val 900"
VAD="--vad-cache-train data/agent_world_stage5/vad_tiny_train \
 --vad-cache-val data/agent_world_stage5/vad_tiny_val \
 --vad-pkl-train data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
 --vad-pkl-val data/nuscenes/vad_nuscenes_infos_temporal_val.pkl"

mkdir -p "$R"
launch () {
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> $tag"
  nohup $PY $AW/train_v6.py $COMMON --device "cuda:$gpu" --tag "$tag" \
      --out "$R/$tag" "$@" > "$R/$tag.log" 2>&1 &
}

launch 0 s5_full     $VAD
launch 1 s5_full_s1  $VAD --seed 1
launch 2 s5_notraj   $VAD --no-neighbor-traj --no-self-traj
launch 3 s5_gtraster --small-window
wait
