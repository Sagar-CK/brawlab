# How did imitation help PPO?

Imitation gave PPO its starting weights. The original PPO run also used a penalty to keep its actions close to those of the imitation policy. We removed the penalty in both controls. A kept the starting weights and B started from random weights.

| Starting weights | Imitation penalty | PPO games | Actions | Test wins out of 700 | Wins against Hard, Extreme and Chosen out of 300 |
| --- | --- | ---: | ---: | ---: | ---: |
| Imitation (original) | 0.02 | 4,096 | 49.0 million | 677 | 290 |
| Imitation (A) | 0 | 4,096 | 48,040,525 | 666 | 279 |
| Random (B) | 0 | 4,096 | 14,259,568 | 12 | 0 |
| Random (B continued) | 0 | 8,192 | 37,713,617 | 15 | 1 |

Each condition ran once with seed 101. All three policies played the [same setups](../ppo-bots-20261128/through-4096.json) for the first 4,096 training games. B played shorter games, so even with twice as many games it took fewer actions than A.

## Check the results

Run this from the repository root with Python 3.11 or later. It uses only the standard library.

```sh
python3 experiments/ppo-controls-20261216/results.py
```

The script rebuilds both training and evaluation schedules, checks their hashes against the frozen plans, follows the checkpoint hashes from each starting policy and matches each game to its scheduled setup and player slot. It prints the action counts and test wins, draws and losses for each control checkpoint.

- [Training](../../analysis/results/ppo-controls/training.csv) has one row per eight games. Actions and policy updates are counts for that round. Each round starts from the previous round's policy.
- [Game scores](../../analysis/results/ppo-controls/matches.csv) contains 70 development games at each of 19 checkpoints and 700 test games at each of the three checkpoints above. Each test covers 350 setups from both player slots. A win earns one point and a draw earns half a point. The table counts wins only.
- To compare with the [original scores](../../analysis/results/checkpoint-bank/matches.csv), select the test rows for one control and training budget, then pair them with the `ppo4096` rows by `setup_id` and `policy_slot`. Levels 6, 7 and 8 are Hard, Extreme and Chosen.

## Training and export

[freeze.py](freeze.py) creates the schedules and initializes B with the same architecture, vocabulary and game data as A. It samples new weights for B. The [PPO update](../../brawl_lab/ppo_pilot.py) skips the imitation reference when the penalty is zero. Both controls keep the original reward, clipping and early stopping rules.

[run.py](run.py) collects offline games and sends each batch to the [serial GPU worker](../../cloud/ppo_controls.py). The worker copy of [the test evaluator](../final-test-20261130/evaluate.py) was named `chosen-followup-20261201/common_evaluation.py`. The launcher and services depend on the private offline game installation, weights and worker configuration. The GPU service reads the billing month, initial meter and spending cap from deployment settings (`PPO_BILLING_MONTH`, `PPO_METER_START`, `PPO_LIMIT`).

With the original local run archive, `results.py --export` regenerates the two tables. It checks the training receipts, retained policies and optimizers, score tables and evaluation archives before writing them. The public tables contain the recorded hashes. Recomputing the weight and archive hashes requires the private files.
