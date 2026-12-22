# Exploratory guidance noise sensitivity analysis

## Motivation

The original five-seed robustness experiment evaluated
Gaussian guidance noise standard deviations of 0.00,
0.05, 0.10 and 0.20.

Extended evaluation produced mean final success rates
of 82.8%, 86.6%, 75.6% and 73.0%, respectively.

An exploratory follow-up investigates the interval
between 0.05 and 0.10 using two intermediate conditions.

## Experimental design

- Guidance noise: 0.07 and 0.09
- Training seeds: 1, 2, 3, 4 and 5
- Environment: NeedlePick-v0
- Training budget: 50000 steps per model
- Demonstrations: original 100 demonstrations
- Extended evaluation: 100 episodes per model
- Evaluation scenario seeds: 500000 to 500099
- Evaluation exploration noise: disabled
- Learning implementation: unchanged

## Analysis

Primary outcome:
- Final extended evaluation success rate

Secondary outcomes:
- Mean episode return
- Normalised learning curve AUC
- Late-training performance fluctuations
- Transient success rate
- Goal-distance trajectories

Results will be compared with the clean baseline
using matched training seeds.

A five-percentage-point reduction relative to the
clean baseline is used as an exploratory descriptive
performance tolerance, not a clinically validated
or statistically established non-inferiority margin.

## Limitations

This follow-up was motivated by observed results
from the original experiment and is therefore exploratory.

The same extended evaluation scenarios are reused
for controlled comparison rather than independent
confirmation.

Five training seeds limit statistical precision.

The experiment cannot establish an exact maximum
tolerable perturbation, guarantee a monotonic noise
response or demonstrate real-world surgical safety.

Both additional conditions and all five training
seeds will be reported regardless of their outcomes.
