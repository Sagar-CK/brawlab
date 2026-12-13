# Frozen self-play evaluation

The challenger is the policy after 256 training games against frozen PPO-4,096. Both policies and all fixtures were frozen before the evaluation. Each setup fixes the stage, the two fighters and the game seed. Both fighters' slots are played, with independent action sampling for the two policies in a duel.

| Series | Setups | Games |
| --- | ---: | ---: |
| Self-play checkpoint vs. PPO-4,096 | 50 | 100 |
| Each checkpoint vs. Dummy on platform stages | 10 | 20 per checkpoint |
| Each checkpoint vs. Chosen | 10 | 20 per checkpoint |

The main measure is the challenger's head-to-head match points per game, with half credit for a draw. A value of 0.5 is even. Net damage is damage dealt minus damage taken. Stock margin is lives taken minus lives lost. The bot comparisons use the difference between the policies on identical fixtures. Each interval resamples whole setups, preserving both slots and both checkpoint results throughout. There are only ten independent setups per bot.

The controller only scores existing weights on Boat. The collector copies sealed groups. From the repository root, run `python3 experiments/selfplay-transfer-20261204/collect.py` to collect them, then `PYTHONPATH=. .venv/bin/python experiments/selfplay-transfer-20261204/report.py` when all five series finish. The audit compares recorded controls with the buttons actually applied and reconstructs the saved observation samples independently for each policy it controls. The per-game scores and interval estimates are written under `runs/selfplay-transfer-20261204`.

After the audit, run `uv run --no-project --with matplotlib --with numpy python experiments/selfplay-transfer-20261204/platforms.py` for the exploratory platform comparison. It counts lives where Dummy waited at least 400 game units above the previously estimated floor. If both policies found Dummy on the same upper platform after a respawn, the figure uses the first matching fixture and life in setup order, showing up to eight seconds from each recording. Each trajectory stops at contact or the end of the life. The per-life counts are descriptive because earlier knockouts determine which respawns a policy sees.

## Original 70-game development benchmark

After the 180 fresh games finish, the frozen self-play checkpoint plays the same five setups from both slots against each of the seven built-in bots. The archived PPO-4,096 and four-hour imitation checkpoints earned 67 and 38.5 match points out of 70 on these fixtures. This follow-up measures whether the head-to-head gain carries over to the bot ladder.

Use the same collector, then run `PYTHONPATH=. .venv/bin/python experiments/selfplay-transfer-20261204/report_development.py`. It pairs recordings by setup and policy slot, verifies the self-play controls and reports scores, damage and lives by difficulty. The 95% intervals resample setups within each difficulty. Results are saved in `runs/selfplay-transfer-20261204/development-selfplay/`.
