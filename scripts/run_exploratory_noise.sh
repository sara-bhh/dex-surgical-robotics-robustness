#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "${CONDA_DEFAULT_ENV:-}" != "dex" ]]; then
    echo "Activate the dex Conda environment first."
    exit 1
fi

python -c "import hydra, torch, numpy, pandas"


shopt -s nullglob

OUTPUT="results/raw/extended_evaluation_exploratory"
LOGS="results/runs/extended_eval_exploratory_logs"

mkdir -p "$OUTPUT" "$LOGS"

sha256sum -c docs/evidence/demonstration_checksum.txt

git diff HEAD --quiet || {
    echo "Commit tracked code changes before training."
    exit 1
}

# Ensure the learning implementation remains unchanged.
git diff --quiet 1da5f8a HEAD -- \
    dex SurRoL train.py eval.py || {
    echo "Unexpected change to the original implementation."
    exit 1
}

echo "===== EXPLORATORY EXPERIMENTS STARTED ====="
date

for seed in 1 2 3 4 5; do

    for sigma in 0.07 0.09; do

        echo
        echo "===== SEED=$seed SIGMA=$sigma ====="

        completed=()

        for run in results/runs/formal_sigma${sigma}_seed${seed}_*; do

            if grep -q '^Finished:' "$run/run_info.txt" &&
               [ -f "$run/model/weights_ep1000.pth" ]; then

                completed+=("$run")

            fi

        done

        if [ "${#completed[@]}" -eq 0 ]; then

            echo "Starting new training run."

            bash scripts/run_robustness.sh "$seed" "$sigma"

            for run in results/runs/formal_sigma${sigma}_seed${seed}_*; do

                if grep -q '^Finished:' "$run/run_info.txt" &&
                   [ -f "$run/model/weights_ep1000.pth" ]; then

                    completed+=("$run")

                fi

            done

        else
            echo "Completed training run already exists."
        fi

        if [ "${#completed[@]}" -ne 1 ]; then

            echo "Expected exactly one completed training run."
            exit 1

        fi

        run="${completed[0]}"
        name=$(basename "$run")
        dest="$OUTPUT/$name"

        if [ -f "$dest/metadata.json" ] &&
           [ -f "$dest/episode_results.csv" ] &&
           [ -f "$dest/step_results.csv" ]; then

            echo "Extended evaluation already completed."
            continue

        fi

        if [ -e "$dest" ]; then

            echo "Incomplete evaluation directory: $dest"
            echo "Stopping to prevent overwriting."
            exit 1

        fi

        echo "Starting extended evaluation."

        { time python -u scripts/evaluate_extended.py \
            "$run" \
            --episodes 100 \
            --start-seed 500000 \
            --output-dir "$OUTPUT"; } \
            2>&1 | tee "$LOGS/$name.log"

    done

done

sha256sum -c docs/evidence/demonstration_checksum.txt

echo "===== ALL EXPLORATORY EXPERIMENTS COMPLETED ====="
date
