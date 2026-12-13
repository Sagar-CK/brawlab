# A second block of self-play

Starting from the policy and optimizer saved after 256 self-play games, the learner plays 256 new games against a frozen copy of that starting policy. The original PPO settings and four-hour imitation reference carry forward. Each of the 32 updates uses eight games from four fresh setups, played from both slots. The endpoint is the learner after the last update.

| Endpoint comparison | New games | Reference |
| --- | ---: | --- |
| Duel with the frozen self-play-256 policy | 100 | 50 fresh setups, both slots |
| Dummy on platform stages | 20 | Archived self-play-256 on the same fixtures |
| Chosen | 20 | Archived self-play-256 on the same fixtures |
| Seven-bot development set | 70 | Archived self-play-256 on the original fixtures |

The duel measures progress against the previous policy. The other three comparisons measure changes on familiar bots. For each comparison, confidence intervals resample whole setups, preserving both slots. The development comparison also preserves the bot difficulties. [Frozen fixtures and starting checkpoint hashes](schedule.json)

Boat runs the single service in this directory. Its deployed `transfer_evaluator.py` comes from [the first transfer evaluation](../selfplay-transfer-20261204/run.py). The saved pilot modules and update 32 supply the training implementation and the initial checkpoint. The controller checks the recorded checkpoint and optimizer hashes before continuing. The service writes separate training and evaluation directories.

From the repository root, run `python3 experiments/selfplay-512-20261204/collect.py` to archive sealed groups. Then run `PYTHONPATH=. .venv/bin/python experiments/selfplay-512-20261204/audit.py` to verify the update chain, both players’ observations and applied controls, and per-game returns. After the last update and all 210 endpoint fixtures, run `PYTHONPATH=. .venv/bin/python experiments/selfplay-512-20261204/endpoint.py` for the paired comparison. Running `PYTHONPATH=. .venv/bin/python experiments/selfplay-512-20261204/tracking.py` syncs verified metrics to the study’s W&B run.
