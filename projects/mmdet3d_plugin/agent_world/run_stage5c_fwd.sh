#!/usr/bin/env bash
# Stage-5c: the SAME shared agent-centric transition, retrained on the
# FORWARD-SHIFTED planner window (see stage5_data.stage5_cfg_fwd).
#
# Why re-train at all: the symmetric stage-5 window reaches 11.75 m ahead, but the
# nuScenes open-loop benchmark scores a 3 s plan over which the ego covers a median
# 16.6 m (p90 29.3 m). Only 35.7% of plans end inside the old target window, so the
# late footprint -- where essentially every scored collision lives -- fell outside
# the imagined world and NO cost model could rank candidates (measured on 120 val
# keyframes: rank AUC 0.49 for the WM, 0.64 even for the GT-FUTURE ceiling).
# Shifting the window forward to 23.75 m raises the covered fraction to 74.7%,
# which is the precondition for criterion 29.4 to be testable at all.
#
#   s5c_full      VAD-base features, GT conditioning (F2: train clean)  <- the claim
#   s5c_full_s1   seed 1 (reproducibility)
#   s5c_notraj    trajectory floor (conditioning control)
#   s5c_gtraster  perfect GT-raster inputs, same window -- perception ceiling
set -u
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/stage5
EPOCHS=${EPOCHS:-30}
COMMON="--train data/agent_world_oracle/v2_train.pkl --val data/agent_world_oracle/v2_val.pkl \
 --epochs $EPOCHS --batch 16 --workers 12 --lr 4e-4 --eval-every 5 --limit-val 900 \
 --window fwd"
VAD="--vad-cache-train data/agent_world_stage5/vad_base_train \
 --vad-cache-val data/agent_world_stage5/vad_base_val \
 --vad-pkl-train data/nuscenes/vad_nuscenes_infos_temporal_train.pkl \
 --vad-pkl-val data/nuscenes/vad_nuscenes_infos_temporal_val.pkl"

mkdir -p "$R"
launch () {
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> $tag"
  nohup $PY $AW/train_v6.py $COMMON --device "cuda:$gpu" --tag "$tag" \
      --out "$R/$tag" "$@" > "$R/$tag.log" 2>&1 &
}

launch 0 s5c_full     $VAD
launch 1 s5c_full_s1  $VAD --seed 1
launch 2 s5c_notraj   $VAD --no-neighbor-traj --no-self-traj
launch 3 s5c_gtraster --small-window
wait
