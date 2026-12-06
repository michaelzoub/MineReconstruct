# Post-Training (`rl/`)

Placeholder for MineReconstruct reinforcement learning post-training configurations, reward-aggregation ablations, and checkpoints.

Once the evaluation pipeline is experimentally validated and built, RL training will optimize the same underlying objectives used on benchmark tasks in [`../bench/`](../bench/README.md). Specific reward weights and aggregation strategies are intentionally not committed yet. See [`../DESIGN.md`](../DESIGN.md#8-benchmark--rl-alignment-deferred-shared-pipeline).

Planned contents:
- Offline reward-aggregation ablations over logged benchmark evaluation metrics.
- Training configurations for Prime Intellect hosted RL / `prime-rl` on `train` splits.
- Reward-hacking audits, checkpoint references, and training evaluation logs.
