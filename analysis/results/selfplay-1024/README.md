# Doubling self-play from 512 to 1,024 games

We continued from the 512-game policy and optimizer. The next 256 games used a frozen copy of self-play 512 as the opponent. In the final 256 games the opponent was self-play 768. We used 768 only as a training opponent. We evaluated 1,024 against self-play 512, PPO 4,096 and all seven built-in bots.

The [training log](training-audit.json) records the eight game returns, the frozen opponent and the resulting policy after each update. Entries 65–96 take the policy from 512 to 768 games. Entries 97–128 take it to 1,024. The [experiment scripts](../../../experiments/selfplay-1024/README.md) describe the schedules and how we checked the recordings.

[The 1,000 evaluation games](matches.csv) use the same columns as [the first six policies](../checkpoint-bank/matches.csv). Each setup appears once per fighter slot. The arm identifies the policy and opponent.

| Arm | Policy | Opponent | Games | Points |
| --- | --- | --- | ---: | ---: |
| duel | Self-play 1,024 | Self-play 512 | 100 | 73.5 |
| anchor-sp512 | Self-play 512 | PPO 4,096 | 100 | 82 |
| anchor-sp1024 | Self-play 1,024 | PPO 4,096 | 100 | 83.5 |
| selfplay1024 | Self-play 1,024 | Seven bots | 700 | 681 |

The direct match and the comparison against PPO use separate sets of 50 new setups. For these three arms the recorded level is a game setting. The second player is a network. For the bot comparison, we reuse the 700 selfplay512 scores from the original table. The main comparison is the change in average lead in lives on these games.

Run `uv run python -m analysis.selfplay_1024` from the project root to reproduce [the results](review.json). The 95% intervals use 50,000 resamples with seed 101, keeping both slots and all compared policies together within each difficulty. The direct interval estimates points for self-play 1,024. Subtracting the other player's points gives twice that score minus 100. Against common opponents the intervals estimate the change from 512 to 1,024.
