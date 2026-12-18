# Formal Experimental Plan

## Research question

To what extent does controlled corruption of propagated expert
guidance actions affect task success, sample efficiency and
training stability in DEX for simulated surgical needle manipulation?

## Hypothesis

Increasing guidance noise is anticipated to reduce learning
efficiency and final task success, although zero-mean noise may
have limited effects on expected actor guidance gradients.

## Experimental conditions

Gaussian guidance noise standard deviations:

- 0.00: clean control
- 0.05: low corruption
- 0.10: medium corruption
- 0.20: high corruption

Each condition will use independent training seeds 1, 2 and 3.

## Controlled parameters

- SurRoL NeedlePick-v0 environment
- 50,000 training environment steps
- Same original 100 expert demonstrations
- Original DEX architecture and learning hyperparameters
- Identical evaluation protocol
- CPU execution
- Matched evaluation scenarios between corresponding seeds
- Independent seeded guidance noise generator

## Evaluation

Evaluation occurs every 5,000 training steps using 20 episodes.

Primary outcome:
- Final evaluation success rate at 50,000 steps.

Secondary outcomes:
- Mean episode return
- Success-rate learning curves
- Area under the success-rate learning curve
- Variation across training seeds

All completed and failed experimental runs will be retained.

## Budget justification

Pilot 02 achieved 95% final evaluation success after 50,000
training steps in approximately 48 minutes.

The reduced budget is intended to preserve meaningful learning
while allowing controlled comparisons on CPU-only hardware.

Pilot 01, Pilot 02 and technical smoke tests will be treated
separately from the formal experimental results.
