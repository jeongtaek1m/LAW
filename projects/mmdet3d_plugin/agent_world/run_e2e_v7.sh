#!/usr/bin/env bash
# Stage-5 E2E: does training the world model THROUGH the planning loss close the
# gap that the frozen/selection setup left open? (GATE_29_4_REPORT.md)
#
#   traj          planner sees predicted neighbour trajectories only  (control)
#   wm_frozen     + frozen WM future latents        (= Stage 4, known null)
#   wm_joint      + WM trained jointly              <- the claim
#   wm_shuffle    frozen WM latents taken from a DIFFERENT scene: identical token
#                 count and parameters, content destroyed (capacity control)
#   wm_joint_aux  joint, WM keeps its prediction loss (guards against the WM
#                 degenerating into plain planner capacity)
#
# Perception is held at GT rasters: the released VAD checkpoints perceive at
# chance on this server, so an image-to-plan run would measure the backbone.
# The arms differ ONLY in the world model, so that costs the comparison nothing.
set -u
PY=/home/jeongtae/miniconda3/envs/GaussianLSS/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/e2e
EPOCHS=${EPOCHS:-20}
COMMON="--epochs $EPOCHS --batch 16 --workers 10"

mkdir -p "$R"
launch () {
  local gpu=$1 arm=$2; shift 2
  echo "GPU$gpu -> $arm"
  nohup $PY $AW/train_e2e_v7.py $COMMON --arm "$arm" --device "cuda:$gpu" \
      --out "$R/$arm" "$@" > "$R/$arm.log" 2>&1 &
}

launch 0 traj
launch 1 wm_frozen
launch 2 wm_joint
launch 3 wm_joint_aux
launch 0 wm_shuffle          # token- and parameter-matched null (shares GPU 0)
wait
echo "[e2e] all arms done"
for a in traj wm_frozen wm_shuffle wm_joint wm_joint_aux; do tail -1 "$R/$a.log"; done
