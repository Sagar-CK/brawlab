# Self-play games 513 through 1,024

The [schedule](schedule.json) fixes four new setups per iteration, each played from both fighter slots. The first 32 iterations use the frozen 512-game policy as the opponent. The next 32 use the frozen 768-game policy. The [training log](../../analysis/results/selfplay-1024/training-audit.json) records the SHA-256 of each opponent and of the policy after each update.

To check the published results from the repository root, run

```sh
uv run pytest tests/analysis/test_selfplay_1024.py
uv run python -m analysis.selfplay_1024
```

The tests compare all 1,000 scores with the frozen setups and check the opponent switch in the training log. The analysis computes the [paired comparisons](../../analysis/results/selfplay-1024/README.md) from those scores and the 700 earlier games against the bots.

## How we ran the experiment

[freeze.py](freeze.py) excluded previously used setups and seeds using the original training archive. [run.py](run.py) resumed the policy and optimizer from iteration 64. It used [the original training loop](../ppo4096-followup-20261202/selfplay.py), [the rollout collector](../ppo-bots-20261128/collect.py) and [the trajectory exporter](../ppo-bots-20261128/pack.py). The two new evaluation schedules are called `duel` for the direct match and `anchor` for the matches against PPO 4,096. The bot games reuse the [reserved evaluation bank](../size-pilot-20261115/final-bank.json).

The runner checks the files deployed on the training machine by SHA-256. Some had different names there.

| Name on the training machine | Source in this repository |
| --- | --- |
| `chosen-followup-20261201/common_evaluation.py` | [Bot evaluator](../final-test-20261130/evaluate.py) |
| `selfplay-512-20261204/transfer_evaluator.py` | [Direct match evaluator](../selfplay-transfer-20261204/run.py) |
| `ppo-bots-20261128/rolling_eval_4096.py` | [Direct match runner](../ppo-bots-20261128/rolling_eval.py) |
| `ppo-bots-20261128/rolling_eval_2048.py` | [Bot match runner](../ppo-bots-20261128/rolling_eval_2048.py) |

Playing new games requires the private game installation, runtime adapters, weights and optimizer state. The recordings and checkpoints are also private. With those files in the original layout, the following commands check the training batches and evaluation games and rebuild the score table.

```sh
uv run python experiments/selfplay-1024/audit_training.py "$PWD" runs/selfplay-1024
uv run python experiments/selfplay-1024/endpoint.py "$PWD" runs/selfplay-1024
uv run python experiments/selfplay-1024/export_scores.py runs/selfplay-1024 /tmp/selfplay-scores.csv
cmp /tmp/selfplay-scores.csv analysis/results/selfplay-1024/matches.csv
```
