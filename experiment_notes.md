# Experiment 1 — Time Penalty Reward Shaping

## Objective
Investigate the effect of a small per-step time penalty on the performance of a reinforcement learning agent in the Gymnasium LunarLander-v3 environment.

## Hypothesis
Adding a small time penalty will reduce average episode duration without significantly decreasing the original-game evaluation score.

## Methodology
- Algorithm: Proximal Policy Optimization (PPO)
- Training budget: 1,001,472 simulation steps per model
- Training seed: 42
- Learning rate: 0.0003
- Time penalty: 0.05 points per simulation step
- Evaluation: 100 identical seeded scenarios per model
- Evaluation scoring: Original, unmodified game reward

## Results
- Average evaluation score increased from approximately 165 to 258.
- Percentage of episodes scoring at least 200 increased from 62% to 95%.
- Average episode duration decreased from approximately 7.65 seconds to 5.10 seconds.
- The modified model demonstrated a more concentrated, higher-scoring reward distribution.

## Conclusion
The experimental results support the hypothesis. The time penalty improved both game performance and episode efficiency under the tested conditions.

## Limitations
Only one training seed was tested for each reward configuration. Additional independent training runs are required to establish reproducibility. A score of 200 or greater is a performance threshold rather than a direct measurement of successful landings.