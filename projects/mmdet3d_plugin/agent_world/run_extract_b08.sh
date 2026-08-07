#!/usr/bin/env bash
# Re-extract VAD-BASE features at the checkpoint's OWN image scale.
#
# The first base extraction ran at SCALE = 0.4, which is VAD-TINY's setting;
# VAD_base_e2e.py uses scales=[0.8] (line 322/348). Everything dumped from that
# run -- BEV features, detections, agent forecasts and the ego plans that the
# planner baseline is measured against -- came from the base checkpoint fed
# half-resolution images, so it is neither the checkpoint's behaviour nor
# comparable to any published number. The extractor now reads the scale from the
# config; this re-dumps both splits.
#
# Sharding is BY SCENE (the BEV stream is temporal: prev_bev must follow its own
# scene), so N GPUs can run disjoint scene sets into one output directory.
set -u
PY=/home/jeongtae/miniconda3/envs/ssr/bin/python
AW=projects/mmdet3d_plugin/agent_world
CFG=projects/configs/VAD/VAD_base_e2e.py
CK=ckpts/VAD_base.pth
SPLIT=${SPLIT:-val}
OUT=${OUT:-data/agent_world_stage5/vad_b08_$SPLIT}
STRIDE=${STRIDE:-1}
NSHARD=${NSHARD:-4}
LOG=work_dirs/agentwm/stage5

mkdir -p "$OUT" "$LOG"
for i in $(seq 0 $((NSHARD - 1))); do
  echo "GPU$i -> shard $i/$NSHARD of $SPLIT"
  nohup $PY $AW/extract_vad_feats.py --config $CFG --ckpt $CK --split "$SPLIT" \
      --out "$OUT" --pool 100 --score-thr 0.10 --stride "$STRIDE" \
      --shard "$i/$NSHARD" --device "cuda:$i" \
      > "$LOG/ext_b08_${SPLIT}_$i.log" 2>&1 &
done
wait
echo "extracted: $(ls $OUT | grep -c npz) npz"
