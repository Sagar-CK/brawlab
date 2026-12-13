# Six policies on the same 700 games

Each policy plays 50 setups at each of seven bot levels, once from each fighter slot. A win earns one point and a draw earns half. These setups were reserved for evaluation and never used for training. The 70 development games used to compare intermediate checkpoints have their own schedule.

| Policy | Wins | Draws | Losses | Points / 700 |
| --- | ---: | ---: | ---: | ---: |
| Imitation | 361 | 14 | 325 | 368 |
| PPO 2,048 | 663 | 10 | 27 | 668 |
| PPO 3,072 | 675 | 12 | 13 | 681 |
| PPO 4,096 | 677 | 11 | 12 | 682.5 |
| Self-play 256 | 673 | 15 | 12 | 680.5 |
| Self-play 512 | 679 | 10 | 11 | 684 |

The [self-play extension](../selfplay-1024/README.md) adds a seventh policy on the same 700 games and compares the last two evaluated checkpoints on fresh setups.

[Per-game scores](matches.csv) contain one row per policy, setup and slot. Match policies on `setup_id` and `policy_slot`. Net damage is damage dealt minus damage taken. Stock margin is lives taken minus lives lost.

[Paired differences](paired-review.json) give changes in total match points, net damage per game and stock margin per game. Each 95% interval uses 50,000 resamples of setups within difficulty, with both slots and policies kept together. The same file gives the seven individual difficulties and the three hardest combined. [Intervals for each policy](arm-intervals.csv) · [Results by stage](by-stage.csv)

Run the following from the repository root to check the scores and paired intervals from the included games.

```sh
PYTHONPATH=. uv run python experiments/checkpoint-bank-20261205/verify_scores.py
```

The [recording audit](../../../experiments/checkpoint-bank-20261205/results.py) checked the three additional checkpoints against the scheduled matchups and recorded inputs. It joined those scores to the three earlier policies by fixture. The [receipt](audit-receipt.json) records the hashes of the audit code, per-game scores and paired results.
