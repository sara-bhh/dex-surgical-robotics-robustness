#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p results/runs

RUN_DIR=$(mktemp -d "$PWD/results/runs/pilot_01_clean_seed1_XXXXXX")

echo "Experiment directory: $RUN_DIR"

{ time python -u train.py \
    task=NeedlePick-v0 \
    agent=dex \
    device=cpu \
    use_wb=False \
    n_train_steps=3000 \
    n_eval=6 \
    n_save=3 \
    n_log=20 \
    n_eval_episodes=5 \
    num_demo=100 \
    seed=1 \
    postfix=pilot_01_clean \
    hydra.run.dir="$RUN_DIR"; } \
    2>&1 | tee "$RUN_DIR/terminal_log.txt"
