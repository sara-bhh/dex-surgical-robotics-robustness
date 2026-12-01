# Robustness of Demonstration-Guided Reinforcement Learning
## Application to Surgical Robot Manipulation

### Project Overview

This project investigates the robustness of demonstration-guided
reinforcement learning in simulated surgical robot manipulation.

The study uses Demonstration-guided EXploration (DEX) and the
SurRoL simulation environment, focusing on the NeedlePick-v0 task.

### Research Question

To what extent does corruption of expert guidance actions affect
the task success rate, sample efficiency and training stability
of demonstration-guided reinforcement learning in simulated
surgical needle manipulation?

### Original Research

This project builds upon:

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

### Proposed Contribution

The proposed contribution investigates controlled corruption
of propagated expert guidance actions under matched experimental
conditions.

The original demonstration dataset will remain unchanged.

The contribution has not yet been implemented.

### Experimental Environment

- Operating system: Windows 11 with Ubuntu through WSL2
- Processor: Intel Core i7-1355U
- RAM: 16 GB
- Graphics: Intel Iris Xe
- Training device: CPU
- Python: 3.8.20
- Gym: 0.15.6
- PyTorch: 2.4.1
- PyBullet: 3.2.7

### Initial Baseline Pilot

The original DEX training pipeline was tested using 3,000
environment training steps and 100 expert demonstrations.

| Metric | Result |
|---|---|
| Training steps | 3000 |
| Training episodes | 60 |
| Configured random seed | 1 |
| Wall-clock runtime | 207.329 seconds |
| Final evaluation success rate | 0% |
| Final mean evaluation return | -50 |

The pilot verified that CPU-based training is operational.
However, meaningful task learning has not yet been demonstrated.

### Repository Structure

- dex/: inherited DEX implementation
- SurRoL/: pinned surgical simulation submodule
- configs/: experimental configurations
- scripts/: reproduction and analysis scripts
- results/: experimental results
- docs/: supporting documentation and evidence
- figures/: research figures

### Reproduction

The original installation instructions are retained in
docs/ORIGINAL_DEX_README.md.

After configuring the environment and generating the required
100 NeedlePick demonstrations, the initial pilot configuration
can be run using:

    bash scripts/run_pilot_01.sh

Complete installation and reproduction instructions will be
expanded as the research progresses.

### Project Status

- Simulation installation and verification: Complete
- Expert demonstration generation and validation: Complete
- Initial CPU training pilot: Complete
- Meaningful baseline reproduction: In progress
- Expert guidance corruption: Planned
- Controlled experiments: Planned
- Final analysis: Planned

### Attribution and Licensing

The inherited DEX and SurRoL implementations are distributed
under their respective MIT licences.

Original copyright and licence notices are retained.

The original implementation remains attributed to its authors.
The proposed robustness investigation represents the intended
coursework contribution.

This repository is an ongoing academic research project.
It does not establish clinical safety or validate performance
on physical surgical robots.
