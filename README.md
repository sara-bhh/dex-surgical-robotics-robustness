# Robustness of Demonstration-Guided Reinforcement Learning
## Application to Surgical Robot Manipulation

## Project Overview

This research investigates the robustness of Demonstration-guided
EXploration (DEX) under imperfect expert guidance in simulated
surgical robot manipulation using the SurRoL NeedlePick-v0 task.

## Research Question

To what extent does corruption of propagated expert guidance actions
affect task success, sample efficiency, training stability and
within-episode behaviour?

## Original Research

Huang et al. (2023), Demonstration-Guided Reinforcement Learning
with Efficient Exploration for Task Automation of Surgical Robot,
ICRA 2023.

- Paper: https://arxiv.org/abs/2302.09772
- DEX: https://github.com/med-air/DEX
- SurRoL: https://github.com/med-air/SurRoL

Original DEX commit:
0307c64ff037d4de85eadf325ac542dfa938b265

Original SurRoL commit:
b0b7068e825fdb9b6872c92b4428829dece64472

Coursework implementation commit:
1da5f8a78dde22522f676dc3eadd2c63d06f5c9d

## Coursework Contribution

- Configurable Gaussian corruption of propagated guidance actions.
- Dedicated random-number generation for guidance corruption.
- Matched experimental comparisons across training seeds.
- Extended evaluation on identical simulation scenarios.
- Sample efficiency and training stability analysis.
- Exploratory intermediate noise sensitivity analysis.
- Within-episode behaviour and transient-success analysis.

Noise is applied after nearest-neighbour guidance selection.
Perturbed guidance actions are clipped to the permitted action bounds.

The original 100 expert demonstrations remain unchanged.
Zero guidance noise preserves the original guidance actions.

## Experimental Design

| Parameter | Setting |
|---|---|
| Environment | NeedlePick-v0 |
| Algorithm | DEX |
| Expert demonstrations | 100 |
| Training steps per model | 50,000 |
| Training seeds | 1, 2, 3, 4, 5 |
| Primary noise conditions | 0.00, 0.05, 0.10, 0.20 |
| Exploratory noise conditions | 0.07, 0.09 |
| Training evaluation interval | 5,000 steps |
| Training evaluation episodes | 20 per checkpoint |
| Extended evaluation episodes | 100 per model |
| Extended scenario seeds | 500000-500099 |
| Episode horizon | 50 steps |
| Evaluation exploration noise | Disabled |
| Training device | CPU |

## Completed Experimental Scale

- 30 trained and validated models.
- 1,500,000 environment training steps.
- 300 training evaluation checkpoints.
- 3,000 extended evaluation episodes.
- 153,000 extended evaluation step records.

The primary experiment contains 20 models.
The exploratory follow-up contains 10 additional models.

The study represents a reduced-budget, single-task reproduction
and extension rather than a complete reproduction of the
published multi-task DEX study.

## Final Results

Extended success rates are means and sample standard deviations
across five independent training seeds.

| Noise SD | Final success (%) | Mean return | Learning AUC | Transient success (%) |
|---|---:|---:|---:|---:|
| 0.00 | 82.8 +/- 8.35 | -24.32 | 0.4944 | 3.0 |
| 0.05 | 86.6 +/- 4.34 | -22.42 | 0.5017 | 0.6 |
| 0.07 | 85.8 +/- 6.87 | -22.23 | 0.5228 | 1.0 |
| 0.09 | 80.6 +/- 15.66 | -24.48 | 0.5306 | 0.6 |
| 0.10 | 75.6 +/- 8.26 | -26.21 | 0.4683 | 3.8 |
| 0.20 | 73.0 +/- 16.32 | -26.83 | 0.4778 | 7.6 |

Learning AUC is calculated over the observed evaluation
checkpoints from 5,000 to 50,000 training steps.

Transient success describes an episode that achieves the
environment success criterion but finishes unsuccessfully.

## Main Findings

- Mild guidance corruption produced comparable or higher mean
  final success than clean DEX.
- Higher corruption produced lower mean final success.
- Performance was sensitive to the training seed.
- Noise SD 0.09 was the highest tested condition within the
  exploratory five-percentage-point performance tolerance.
- High corruption increased average transient success.
- Late-training fluctuations did not exhibit a clear monotonic
  relationship with noise intensity.

All approximate paired 95% confidence intervals included zero.
The observed differences therefore do not establish definitive
improvements, deterioration or a precise robustness threshold.

## Research Figures

### Learning curves

![Learning curves](figures/six_condition_training/learning_curves.png)

### Final noise sensitivity

![Noise sensitivity](figures/six_condition_evaluation/noise_sensitivity.png)

### Paired uncertainty analysis

![Paired sensitivity](figures/six_condition_evaluation/paired_noise_sensitivity.png)

### Episode outcomes

![Episode outcomes](figures/six_condition_evaluation/episode_outcomes.png)

### Within-episode behaviour

![Within-episode behaviour](figures/six_condition_evaluation/within_episode_behaviour.png)

### Validated transient-success example

![Transient success](figures/qualitative/transient_success_sequence.png)

The selected simulation replay was validated against its original
initial observation, rewards, success sequence and goal-distance
trajectory.

## Experimental Environment

- Windows 11 with Ubuntu through WSL2
- Intel Core i7-1355U
- 16 GB RAM
- Intel Iris Xe graphics
- CPU training
- Python 3.8.20
- Gym 0.15.6
- PyTorch 2.4.1
- PyBullet 3.2.7

## Repository Structure

- dex/: DEX implementation and coursework changes.
- SurRoL/: pinned surgical simulation submodule.
- configs/: original and pilot configurations.
- scripts/: training, evaluation and analysis scripts.
- results/raw/: archived experimental data.
- results/analysis/: processed results.
- results/qualitative/: qualitative simulation evidence.
- figures/: research figures in PNG and PDF formats.
- docs/: experimental protocols and supporting documentation.
- docs/evidence/: demonstration checksums and software versions.
- docs/licenses/: original licence notices.

## Reproducibility

### Regenerate analysis from archived data

The quantitative analysis can be regenerated without retraining
the reinforcement learning models.

Using the configured Python environment:

    conda activate dex
    python scripts/analyse_six_condition_training.py
    python scripts/analyse_six_condition_evaluation.py
    python scripts/plot_transient_success.py

### Reproduce training

Original installation instructions are retained in
docs/ORIGINAL_DEX_README.md.

A compatible environment and demonstration dataset are required.

Verify demonstration dataset integrity:

    sha256sum -c docs/evidence/demonstration_checksum.txt

Run a clean baseline experiment:

    bash scripts/run_robustness.sh 1 0.00

Run a corrupted guidance experiment:

    bash scripts/run_robustness.sh 1 0.05

These commands launch new training runs.

Large model checkpoints and local training directories
are excluded from version control.

The exact original demonstration dataset is included in
data/demonstrations/.

See [Reproducibility Guide](docs/REPRODUCIBILITY.md)
for installation, dataset restoration, training and
evaluation instructions.

## Supporting Documentation

- docs/DEMONSTRATIONS.md
- docs/EXPERIMENT_PLAN.md
- docs/EXTENDED_EVALUATION_PROTOCOL.md
- docs/EXPLORATORY_NOISE_PROTOCOL.md
- docs/ORIGINAL_DEX_README.md

## Limitations

- Single simulated surgical manipulation task.
- Reduced 50,000-step training budget.
- Five independent training seeds per condition.
- Approximate statistical intervals conditional on fixed scenarios.
- Gaussian corruption simplifies imperfect expert guidance.
- Intermediate noise conditions were selected exploratorily.
- Qualitative recordings illustrate individual episodes.
- No evaluation on physical surgical robots.

This study does not establish clinical safety.

## Attribution and Licensing

The inherited DEX and SurRoL implementations are distributed
under their respective MIT licences.

Original copyright and licence notices are retained.

The controlled guidance corruption implementation and robustness
investigation constitute the coursework contribution.


## Coursework Context

This investigation was conducted for the Imperial College London
coursework Application and Scientific Reporting of RL Methods
to Real-World Problems (2026-27).

## Generative AI Acknowledgement

I used ChatGPT (OpenAI, https://chatgpt.com/;
GPT-6.2, with earlier model versions not independently
recorded) to assist with understanding reinforcement
learning concepts, experimental planning, code
implementation, debugging, statistical analysis,
figure generation, literature searches, interpretation
of results, repository documentation, and the drafting
and revision of the research paper.

I used ChatGPT's built-in web search and file-review
capabilities for literature identification, reference
checking, and review of experimental evidence and
research-paper drafts.

All reported experimental results were obtained from actual
training and evaluation runs conducted on my local computing
environment and are traceable to the archived raw results,
configuration files and experimental logs.

I confirm that the submitted work is my own and take
responsibility for the accuracy, implementation,
interpretation and scientific conclusions of the work.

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


## Fresh Environment Reproducibility Validation

The recorded software environment was recreated from a
fresh public repository clone in a separate Conda
environment on the original hardware.

Simulation checks, guidance corruption tests and dataset
integrity verification passed.

Regenerated numerical analysis outputs were identical to
the original archived results.

See docs/evidence/fresh_environment_validation.txt.

Independent hardware reproduction and complete model
retraining were not performed.
