#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

DATASET="SurRoL/surrol/data/demo/data_NeedlePick-v0_random_100.npz"

if [ -f "$DATASET" ]; then
    echo "Demonstration dataset already exists."
    echo "Stopping to prevent accidental overwriting."
    exit 1
fi

mkdir -p SurRoL/surrol/data/demo

python -u SurRoL/surrol/data/data_generation.py \
    --env NeedlePick-v0
