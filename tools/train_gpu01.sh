#!/usr/bin/env bash
# Train base LAW E2E model on nuScenes using GPUs 0 and 1.
# Mirrors tools/nusc_my_train.sh but pins CUDA devices 0,1 and a distinct port.
set -e
cd /home/jeongtae/LAW

CONFIG=projects/configs/law/default.py
WORKDIR=work_dirs/law/default
PORT=${PORT:-29517}

export CUDA_VISIBLE_DEVICES=0,1
export PYTHONPATH=/home/jeongtae/LAW:$PYTHONPATH
# use the `vad` conda env interpreter for all spawned dist workers
export PATH=/home/jeongtae/miniconda3/envs/vad/bin:$PATH
# avoid cpu oversubscription with 2 dist workers
export OMP_NUM_THREADS=8

mkdir -p "$WORKDIR"

python -m torch.distributed.launch --nproc_per_node=2 --master_port=$PORT \
    tools/train.py "$CONFIG" \
    --work-dir "$WORKDIR" \
    --launcher pytorch \
    --deterministic \
    --cfg-options evaluation.jsonfile_prefix="$WORKDIR"/eval/results
