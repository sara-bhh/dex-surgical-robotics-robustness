# Reproducibility Guide

## 1. Scope

This guide documents the reproduction of the completed
DEX guidance robustness investigation using NeedlePick-v0.

The study comprises 20 primary models and 10 exploratory
models, each trained for 50,000 environment steps.

## 2. Repository setup

    git clone --recursive --branch guidance-robustness https://github.com/sara-bhh/dex-surgical-robotics-robustness.git
    cd dex-surgical-robotics-robustness
    git submodule update --init --recursive

Original DEX commit:

    0307c64ff037d4de85eadf325ac542dfa938b265

Original SurRoL commit:

    b0b7068e825fdb9b6872c92b4428829dece64472

Coursework guidance corruption implementation:

    1da5f8a

## 3. Software environment

The experiments were conducted using Ubuntu through WSL2
on Windows 11.

Hardware:

- Intel Core i7-1355U processor
- 16 GB RAM
- Intel Iris Xe graphics
- CPU-based model training

Principal software versions:

- Python 3.8.20
- PyTorch 2.4.1
- Gym 0.15.6
- PyBullet 3.2.7
- NumPy 1.24.4
- Pandas 2.0.3
- Matplotlib 3.7.5
- SciPy 1.10.1
- Hydra Core 1.3.8

The complete recorded package environment is provided
in environment.yml.

Suggested environment recreation:

    conda env create -f environment.yml
    conda activate dex
    python -m pip install --no-deps -e SurRoL/
    python -m pip install --no-deps -e .

Following the original DEX installation instructions,
SurRoL tasks must be registered with Gym.

The original instructions specify adding:

    import surrol.gym

to the installed gym/envs/__init__.py file.

Verify environment registration:

    python -c "import gym; print(gym.spec('NeedlePick-v0'))"

Run the simulation smoke test:

    python scripts/needlepick_test.py

The recorded environment was used successfully for the
reported experiments. Recreation in a separate Conda environment on the
original hardware was successfully verified.
Independent hardware reproduction was not performed.

Platform-specific graphics and system dependencies may
require additional configuration.

## 4. Original demonstration dataset

The exact 100 scripted expert demonstrations used in
all experimental conditions are included in:

    data/demonstrations/data_NeedlePick-v0_random_100.npz

Restore the dataset to the location expected by DEX:

    mkdir -p SurRoL/surrol/data/demo

    cp data/demonstrations/data_NeedlePick-v0_random_100.npz \
        SurRoL/surrol/data/demo/

Verify the dataset:

    sha256sum -c docs/evidence/demonstration_checksum.txt

The original demonstration collection seed was not
explicitly recorded.

Regenerating demonstrations is therefore not guaranteed
to reproduce the original dataset.

Use the archived dataset for matched reproduction.

See docs/DEMONSTRATIONS.md for dataset properties.

## 5. Guidance corruption validation

    python scripts/test_guidance_noise.py

The original demonstrations are not modified.

Gaussian noise is applied to propagated guidance actions
after nearest-neighbour guidance selection.

The perturbed actions are clipped to the permitted
action bounds.

## 6. Baseline training

    bash scripts/run_robustness.sh 1 0.00

## 7. Corrupted guidance training

Example:

    bash scripts/run_robustness.sh 1 0.05

The supported training seeds are 1, 2, 3, 4 and 5.

Primary experimental conditions:

    0.00 0.05 0.10 0.20

Exploratory experimental conditions:

    0.07 0.09

All conditions use the same learning implementation,
training budget and original demonstration dataset.

The training wrapper records the Git commit, training seed,
noise standard deviation, runtime, configuration and logs.

New training runs are stored under results/runs/.

The tracked repository must be clean before training.

Typical observed training runtime was approximately
45-50 minutes per model on the recorded CPU hardware.

Runtime varies with hardware and system load.

## 8. Extended evaluation

Identify the completed training directory reported
by the training wrapper.

Evaluate its final checkpoint using:

    python scripts/evaluate_extended.py \
        PATH_TO_COMPLETED_RUN \
        --episodes 100 \
        --start-seed 500000 \
        --output-dir results/runs/reproduction_evaluation

Replace PATH_TO_COMPLETED_RUN with the actual directory.

All reported extended evaluations use:

- 100 episodes per model
- Scenario seeds 500000-500099
- A 50-step episode horizon
- Disabled exploration noise

The output includes episode-level results, step-level
results and checkpoint metadata.

New reproduction outputs should be kept separate from
the original archived research results.

## 9. Regenerate quantitative results

The final analysis can be regenerated from the archived
raw results without retraining or loading model checkpoints.

    conda activate dex

    python scripts/analyse_six_condition_training.py

    python scripts/analyse_six_condition_evaluation.py

Training analysis outputs:

    results/analysis/six_condition_training/
    figures/six_condition_training/

Extended evaluation outputs:

    results/analysis/six_condition_evaluation/
    figures/six_condition_evaluation/

The analyses include individual seed performance,
learning curves, normalised success AUC, late-training
fluctuations, paired differences, approximate confidence
intervals, episode outcomes and goal-distance trajectories.

## 10. Regenerate qualitative figures

    python scripts/plot_transient_success.py

The selected transient-success episode is described
by its recording metadata and original step-level data.

The replay was validated against the original recorded
trajectory.

Qualitative simulation videos and snapshots are included
under results/qualitative/.

## 11. Experimental evidence

The archived raw data include the original three-seed
investigation, additional training seeds and exploratory
intermediate noise conditions.

Completed experimental scale:

- 30 trained models
- 1,500,000 environment training steps
- 300 training evaluation checkpoints
- 3,000 extended evaluation episodes
- 153,000 evaluation step records

Interrupted runs are excluded from aggregate results.

Model checkpoints and local training directories are
not included in Git because they are not required to
regenerate the reported quantitative analysis.

## 12. Limitations

Independent environment recreation has not been verified.

Identical numerical results across different hardware
and software platforms are not guaranteed.

The intermediate noise conditions were selected
exploratorily in response to the primary findings.

The study is limited to a single simulated task and
does not establish clinical safety or real-world
surgical robot reliability.

## Trained Model Checkpoints

The 30 validated final experimental model checkpoints
are available in a separate archive:

[Download DEX final checkpoints](https://imperiallondon-my.sharepoint.com/:u:/r/personal/sb1723_ic_ac_uk/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fsb1723%5Fic%5Fac%5Fuk%2FDocuments%2FRL%20Coursework%2FDEX%5Ffinal%5Fcheckpoints%2Ezip&parent=%2Fpersonal%2Fsb1723%5Fic%5Fac%5Fuk%2FDocuments%2FRL%20Coursework&share=cQoRmsO9S2LmRKL2FjfotPeeEgUDnmhQaSOiuwqXdCDs4Yz0pg)

The archive contains the final trained weights, model
configurations, run metadata and SHA-256 checksums.

Access is restricted to authorised Imperial College London
accounts through institutional OneDrive.

The checkpoints are not included in the supplementary ZIP
or Git repository.

To restore the checkpoints, extract the archive into a fresh
clone of the coursework repository.

Verify checkpoint integrity from the repository root:

    sha256sum -c checkpoint_checksums.txt

The checkpoints allow evaluation of the trained policies
without repeating the original training experiments.

The archived raw results remain sufficient to reproduce
the quantitative analysis without model checkpoints.


## Fresh Environment Validation

On 23 December 2026, the public coursework repository
was cloned into a separate directory and its recorded
software environment recreated in a separate Conda
environment named dex_repro_test.

DEX and SurRoL were installed successfully. Automatic
Gym registration was configured using the documented
SurRoL import modification.

The demonstration checksum, simulation smoke test and
all guidance corruption validation tests passed.

The final six-condition training and extended evaluation
analyses were regenerated. Their numerical output files
were identical to the original archived analysis files.

The transient-success figure was also regenerated.

The validation was conducted on the original hardware.
It did not involve retraining the 30 experimental models
or reproducing their evaluation trajectories.

Validation evidence is recorded in:

    docs/evidence/fresh_environment_validation.txt
