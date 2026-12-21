# Extension to Five Independent Training Seeds

Date: 21 December 2026

## Motivation

The initial investigation comprised four guidance noise
conditions and three independent training seeds per
condition.

An extended evaluation of 100 matched scenarios per
trained policy revealed substantial between-seed
variability, particularly at the highest noise level.

At sigma = 0.20, 35 of the 36 transient-success episodes
were associated with training seed 3.

The study is therefore extended to five independent
training seeds per condition to better characterise
between-policy variability.

## Experimental Controls

- Task: NeedlePick-v0
- Algorithm: DEX
- Guidance noise: 0.00, 0.05, 0.10, 0.20
- Training seeds: 1, 2, 3, 4, 5
- Training steps: 50000 per policy
- Expert demonstrations: 100, unchanged
- Device: CPU
- Existing training hyperparameters: unchanged
- Extended evaluation episodes: 100 per policy
- Matched scenario seeds: 500000 to 500099
- Exploration noise during evaluation: disabled

## Final Experimental Budget

- 20 independently trained policies
- 1000000 total environment training steps
- 2000 extended evaluation episodes

The extension was motivated by the initial results.
No further training seeds will be added based on whether
the final results support the working hypothesis.

The original three-seed data and analyses will be retained.
