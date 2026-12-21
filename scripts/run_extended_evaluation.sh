#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

OUTPUT="results/raw/extended_evaluation"
LOGS="results/runs/extended_eval_logs"

mkdir -p "$OUTPUT" "$LOGS"

sha256sum -c docs/evidence/demonstration_checksum.txt

CHECKPOINT_COUNT=$(find results/runs/formal_* \
    -name "weights_ep1000.pth" | wc -l)

test "$CHECKPOINT_COUNT" -eq 12

echo "===== EXTENDED EVALUATION STARTED ====="
date

for run in results/runs/formal_*; do

    if ! grep -q '^Finished:' "$run/run_info.txt"; then
        echo "Skipping interrupted training run: $run"
        continue
    fi

    name=$(basename "$run")
    dest="$OUTPUT/$name"

    if [ -f "$dest/metadata.json" ] &&
       [ -f "$dest/episode_results.csv" ] &&
       [ -f "$dest/step_results.csv" ]; then

        echo "Already evaluated: $name"
        continue
    fi

    if [ -e "$dest" ]; then
        echo "Incomplete evaluation directory: $dest"
        echo "Stopping to prevent accidental overwriting."
        exit 1
    fi

    echo
    echo "===== EVALUATING $name ====="
    date

    { time python -u scripts/evaluate_extended.py \
        "$run" \
        --episodes 100 \
        --start-seed 500000 \
        --output-dir "$OUTPUT"; } \
        2>&1 | tee "$LOGS/$name.log"

done

echo "===== EXTENDED EVALUATION COMPLETED ====="
date
