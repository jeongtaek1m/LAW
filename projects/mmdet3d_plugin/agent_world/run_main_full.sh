#!/usr/bin/env bash
# MAIN MODEL, full schedule. Not an ablation sweep -- this is the headline number.
#
#   main_s0/1/2   the design's model: shared agent-centric BEV world model trained
#                 jointly with the ego planner (3 seeds, so the number has a spread)
#   base          the same planner WITHOUT the world model -- the reference the
#                 headline is compared against
#
# 60 epochs (3x the earlier probe runs). Perception is GT rasters; neighbour
# conditioning is the Stage-3 predictor's forecasts; the target is the GT ego
# future; metrics are the nuScenes ST-P3 L2 / collision on all 2437 val keyframes.
set -u
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/main
EPOCHS=${EPOCHS:-60}
COMMON="--epochs $EPOCHS --batch 16 --workers 10"

mkdir -p "$R"
run () {
  local gpu=$1 tag=$2 arm=$3 seed=$4
  echo "GPU$gpu -> $tag ($arm, seed $seed)"
  nohup $PY $AW/train_e2e_v7.py $COMMON --arm "$arm" --seed "$seed" \
      --device "cuda:$gpu" --out "$R/$tag" > "$R/$tag.log" 2>&1 &
}

run 0 main_s0 wm_joint_aux 0
run 1 main_s1 wm_joint_aux 1
run 2 main_s2 wm_joint_aux 2
run 3 base    traj         0
wait
echo "[main] done"
for t in base main_s0 main_s1 main_s2; do tail -1 "$R/$t.log"; done
