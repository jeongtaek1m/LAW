#!/usr/bin/env bash
# TRUE image-input end-to-end: cameras -> BEV -> agent-centric world model -> plan.
#
#   e2e_wm    the design's pipeline, one differentiable path from raw images
#   e2e_base  same backbone, same lift, same planner; the world model's imagined
#             FUTURE latents are replaced by the encoded PRESENT crop, so both arms
#             see the images and both push gradient into the backbone -- the only
#             difference is whether the scene is predicted forward
#
# Two seeds per arm, one GPU each. Seeds matter here: every underpowered
# comparison in this project has had to be walked back.
set -u
PY=/home/jeongtae/miniconda3/envs/ssr/bin/python
AW=projects/mmdet3d_plugin/agent_world
R=work_dirs/agentwm/e2e_image
EPOCHS=${EPOCHS:-8}
mkdir -p "$R"

run () {
  local gpu=$1 arm=$2 seed=$3 tag=$4
  echo "GPU$gpu -> $tag"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=/home/jeongtae/LAW nohup $PY $AW/train_e2e_image.py \
      --arm "$arm" --seed "$seed" --epochs "$EPOCHS" --batch 6 --workers 6 \
      --device cuda:0 --out "$R/$tag" > "$R/$tag.log" 2>&1 &
}
run 0 e2e_wm   0 wm_s0
run 1 e2e_wm   1 wm_s1
run 2 e2e_base 0 base_s0
run 3 e2e_base 1 base_s1
wait
echo "[e2e_image] done"
for t in base_s0 base_s1 wm_s0 wm_s1; do tail -1 "$R/$t.log"; done
