# Expert Demonstration Dataset

## Environment

NeedlePick-v0 using the SurRoL simulation environment.

## Dataset Properties

- Successful demonstrations: 100
- Collection attempts: 100
- Scripted expert success rate: 100%
- Collection runtime: 173.8 seconds
- Actions per episode: 50
- Observations per episode: 51
- Total transitions: 5000
- Action dimensionality: 5
- Recorded action range: -0.5 to +0.5
- Numerical integrity checks: Passed

## Generation

From the repository root, with the required Python
environment activated:

    mkdir -p SurRoL/surrol/data/demo
    python SurRoL/surrol/data/data_generation.py --env NeedlePick-v0

## Dataset Filename

data_NeedlePick-v0_random_100.npz

## Experimental Control

The same original dataset will be used across all
experimental conditions.

The original dataset will remain unchanged throughout
the robustness investigation.

Its SHA-256 checksum is recorded in
docs/evidence/demonstration_checksum.txt.

The original collection seed was not explicitly recorded.
Regenerating the dataset may therefore produce different
demonstrations.

The exact original dataset is archived in
data/demonstrations/data_NeedlePick-v0_random_100.npz.
Restoration and checksum verification instructions are
provided in docs/REPRODUCIBILITY.md.

The 100% success rate describes the scripted expert
controller, not a trained DEX policy.
