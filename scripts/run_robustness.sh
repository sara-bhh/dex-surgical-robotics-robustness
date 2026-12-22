#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

SEED="${1:?Provide a training seed}"
SIGMA="${2:?Provide a guidance noise standard deviation}"

case "$SEED" in
    1|2|3|4|5) ;;
    *) echo "Invalid seed"; exit 1 ;;
esac

case "$SIGMA" in
    0.00|0.05|0.07|0.09|0.10|0.20) ;;
    *) echo "Invalid noise condition"; exit 1 ;;
esac

# Verify the committed implementation and demonstration dataset.
git diff HEAD --quiet || {
    echo "Commit tracked code changes before training."
    exit 1
}

sha256sum -c docs/evidence/demonstration_checksum.txt

mkdir -p results/runs

RUN_DIR=$(mktemp -d \
    "$PWD/results/runs/formal_sigma${SIGMA}_seed${SEED}_XXXXXX")

echo "Experiment directory: $RUN_DIR"

{
    echo "Git commit: $(git rev-parse HEAD)"
    echo "Seed: $SEED"
    echo "Guidance noise: $SIGMA"
    echo "Started: $(date -Iseconds)"
} > "$RUN_DIR/run_info.txt"

{ time python -u train.py \
    task=NeedlePick-v0 \
    agent=dex \
    device=cpu \
    use_wb=False \
    n_train_steps=50000 \
    n_eval=10 \
    n_save=5 \
    n_log=100 \
    n_eval_episodes=20 \
    num_demo=100 \
    seed="$SEED" \
    agent.guidance_noise_std="$SIGMA" \
    postfix="formal_sigma${SIGMA}_seed${SEED}" \
    hydra.run.dir="$RUN_DIR"; } \
    2>&1 | tee "$RUN_DIR/terminal_log.txt"

echo "Finished: $(date -Iseconds)" >> "$RUN_DIR/run_info.txt"

echo "===== FINAL EVALUATION ====="
tail -n 1 "$RUN_DIR/eval.csv"

echo "Results directory: $RUN_DIR"
