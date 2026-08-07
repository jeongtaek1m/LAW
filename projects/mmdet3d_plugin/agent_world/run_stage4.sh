#!/usr/bin/env bash
# Stage 4 on the oracle (design Sec. 11, Q5, criterion 29.4): ego refiner arms.
#
#   traj      refiner sees predicted neighbour trajectories only (risk-8 control)
#   wm        + frozen wm_sched future latents under predicted conditioning
#   traj_gt   refiner with GT neighbour trajectories (motion-oracle reference)
#   wm_s1     second seed of the claim arm
#
# All arms share the SAME initial ego plan (the Stage-3 motion predictor's), the
# same architecture and the same training budget; `traj` merely zeroes the WM
# memory tokens, so the comparison is content-matched.
set -eu
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/v6
M=$R/motion
COMMON="--pred-train $M/pred_train.npz --pred-val $M/pred_val.npz \
 --epochs 12 --batch 16 --workers 10 --limit-val 900"

launch () {
  local gpu=$1 tag=$2; shift 2
  echo "GPU$gpu -> refiner_$tag"
  nohup $PY $AW/refiner_v6.py $COMMON --device "cuda:$gpu" \
      --out "$R/refiner_$tag" "$@" > "$R/refiner_$tag.log" 2>&1 &
}

launch 0 traj    --arm traj
launch 1 wm      --arm wm --wm-ckpt $R/wm_sched/ckpt.pth
launch 2 traj_gt --arm traj_gt
launch 3 wm_s1   --arm wm --wm-ckpt $R/wm_sched/ckpt.pth --seed 1
wait
echo "[stage4] all refiner arms done"
