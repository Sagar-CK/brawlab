# Brawl Lab

How far can a fighting-game agent get by copying an expert, and what does it gain from reinforcement learning and self-play? We study this in Brawlhalla, a platform fighting game where taking damage makes the next hit send a fighter farther and crossing the arena boundary costs a life (a **stock**).

![A Brawlhalla match beside the recorded positions of Petra, Lin Fei, the platforms, and a weapon pickup](figures/game-state/game-state.png)

**Figure 1. Recorded game state, 31 seconds into a match.** Arrows trace half a second of recorded movement behind each fighter; the dashed ring marks the 100-unit pickup radius. Every 16 milliseconds the **policy**, a neural network that chooses buttons from the last 32 ticks of game state, reads both fighters' positions, velocities, damage, lives, weapons, and recent buttons alongside loose items and stage geometry, and samples one of the 1,024 combinations of the ten game buttons. [Figure 1(b) in the paper](figures/pdf/playing.pdf)

We built an offline environment that exposes the game state every 16 milliseconds and waits for the policy to choose its buttons. We recorded [36,007 games](experiments/size-pilot-20261115/data-summary.json) pairing each state with the buttons pressed by Chosen, the strongest built-in bot.

We trained the policy for four hours by **behavior cloning** (imitation) on 32,417 of those games. We then fine-tuned the same network from its own games with **Proximal Policy Optimization (PPO)** for 4,096 training games against the Medium, Hard, Extreme, and Chosen bots, followed by four 256-game rounds of **self-play** against the frozen previous policy.

![Imitation and PPO after 4,096 training games against each built-in bot on the 700 test games, with the Chosen reference](figures/png/ladder.png)

**Figure 2. Imitation and PPO 4,096 on the 700 test games.** Each row is 100 matched test games against one built-in bot. Vertical ticks mark the **Chosen reference**, the Chosen bot playing in the policy's place on a separate set of 100 games per opponent.

## Results on the 700 test games

A **setup** fixes the stage, both fighters, the opponent difficulty, and the game seed. The **test games** reserve 50 setups for each of seven opponents (Dummy, Weak, Easy, Medium, Hard, Extreme, and Chosen), played twice from opposite fighter slots (700 games per policy). A win earns one match point, a draw earns half, and a loss earns none. The 70 **development games** (five setups per opponent from both slots) tracked intermediate checkpoints and imitation variants. None of the test or development seeds appeared in training.

| Policy | Wins / draws / losses | Points / 700 | Hard through Chosen / 300 | Net damage / game | Lead in lives / game |
| --- | ---: | ---: | ---: | ---: | ---: |
| Imitation (4 h) | 361 / 14 / 325 | 368.0 | 2.5 | −43.0 | +0.03 |
| PPO 2,048 | 663 / 10 / 27 | 668.0 | 275.5 | +340.1 | +2.28 |
| PPO 3,072 | 675 / 12 / 13 | 681.0 | 286.5 | +338.1 | +2.40 |
| PPO 4,096 | 677 / 11 / 12 | 682.5 | 290.0 | +335.2 | +2.39 |
| Self-play 256 | 673 / 15 / 12 | 680.5 | 288.0 | +360.5 | +2.46 |
| Self-play 512 | 679 / 10 / 11 | 684.0 | 288.0 | +356.3 | +2.48 |
| Self-play 1,024 | 677 / 8 / 15 | 681.0 | 284.0 | +343.4 | +2.43 |

Moving from imitation to PPO 4,096 gained 314.5 match points (paired 95% CI +303.0 to +325.5), including 287.5 points on the 300 games against Hard, Extreme, and Chosen (+280.5 to +293.5) and 96 wins of 100 against Chosen itself. Confidence intervals resample whole setups within each difficulty (50,000 resamples), keeping both slots and compared policies paired. Clean wins (zero lives lost) rose from 194 for imitation to 422 at PPO 2,048 and 426 at PPO 4,096, while games decided within one life fell from 125 at PPO 2,048 to 90 at PPO 4,096. [Six-policy bank tables and intervals](analysis/results/checkpoint-bank/README.md) · [Self-play extension](analysis/results/selfplay-1024/README.md) · [Per-bot statistical analysis](analysis/results/README.md)

## Imitation and rare states

The policy encodes each fighter, item, active power, platform, and stage surface through two entity self-attention layers, then passes the last 32 ticks through an 8-layer, 8-head causal transformer of width 256 (10.5 million parameters, median 8.0 ms per decision on one CPU thread). Four linear heads predict the next four ticks of buttons; during play the model samples from the next-tick head. [Policy model](brawl_lab/state_v6.py) · [Imitation trainer](brawl_lab/train_v6.py)

On the 32,417 training games, four hours of imitation on one H100 GPU (54,573 AdamW updates) reached 91% next-action accuracy on held-out demonstrations and beat Weak, Easy, and Medium, yet scored only 2.5 of 300 test points against Hard, Extreme, and Chosen. Changing model width, history length, attention, visible inputs, training duration, or example weighting did not close that gap on the 70 development games, where the Chosen reference scored 61 and every imitation variant lost all 30 games against the three hardest bots.

We scored the most probable next action on 57,128 ticks from 128 validation games. Repeating the previous buttons scored 85.8%. The 8,105 times Chosen changed buttons accounted for 14.2% of ticks and 81.9% of errors after four hours. Accuracy on those changes was 48.3% after four hours, 47.9% after six and 48.6% after eight. [Validation counts](analysis/results/imitation-validation.csv)

| Variant | Development score / 70 | Notes |
| --- | ---: | --- |
| Baseline imitation (width 256, 32 ticks, entity attention, 4 h) | 38.5 | Starting checkpoint for PPO |
| Width 512 (64 ticks, pooled) vs. width 256 (64 ticks, pooled) | 37.5 vs. 36.0 | 173 vs. 174 wins on 350 games; 17.9 vs. 6.3 ms/decision |
| Shorter history without entity attention (32 ticks, pooled) | 36.5 | Adding entity attention raised score to 38.5 |
| Loose weapons hidden / opponent buttons hidden | 34.0 / 36.5 | Hiding loose weapons cost 4.5 points (95% CI −7.5 to −1.0) |
| Longer imitation (6 h / 8 h) | 37.0 / 38.0 | Held-out loss flat across widths 256, 384, and 512 |
| Success-weighted imitation (4 h) | 37.0 | Upweights examples followed by damage or knockouts |

![Time spent by the imitation policy in rare demonstration states and lives lost within two seconds](figures/png/state-coverage.png)

**Figure 3. Rare-state exposure under imitation.** States discretize fighter screen position, vertical speed, horizontal separation, and air-jump usage every 256 ms across 524 imitation test games against Weak through Chosen and 1,724 weighted held-out Chosen demonstrations. [State-coverage script](experiments/imitation-state-coverage-20261205/coverage.py) · [Published summary](analysis/results/state-coverage/review.json)

In the 524 test games with enough [matching expert examples](analysis/results/state-coverage/protocol.md), the imitation policy spent 10.5% of its active time in states among the least-visited 5% of demonstrations, compared with 5.3% for Chosen in held-out recordings (difference +5.3 percentage points, 95% CI +5.0 to +5.5), rising from 5.5% against Weak to 14.3% against Chosen. Within two seconds of a rare state it lost a life 11.4% of the time, compared with 1.9% after other states. An earlier DAgger pilot on a prior model and evaluator won 1 of 90 games against the three hardest bots against 6 for its matched imitation control.

## PPO against the bots

Each PPO iteration played eight new games (one setup each against Medium, Hard, Extreme, and Chosen, from both slots) and updated the weights using generalized advantage estimation ($\gamma = 0.995$, $\lambda = 0.95$), clipped policy updates ($\epsilon = 0.2$), a KL penalty toward the fixed imitation policy ($\beta = 0.02$), and early stopping at estimated KL 0.01. Reward gave $+0.01$ per point of net damage, $+1$ per life taken, $-1$ per life lost, and an extra $-1$ penalty for losing a life below 50 damage. We ran 512 iterations (4,096 games, 49.0 million actions, 23,531 optimizer steps). [PPO primitives](brawl_lab/ppo_core.py) · [PPO round loop](brawl_lab/ppo_pilot.py)

![PPO training reward and development wins against Hard, Extreme, and Chosen across PPO and self-play checkpoints](figures/png/progress.png)

**Figure 4. Learning across PPO and self-play.** Training reward averages the trailing 128 games. Development wins track the 30 games against Hard, Extreme, and Chosen at the checkpoints shown.

Net damage moved before match points: by 128 training games, net damage on the 70 development games had already risen by +44.1 per game (95% CI +13.6 to +75.2), while development wins against the three hardest bots climbed from 0 at imitation to 27 of 30 at 2,048 games and plateaued at 28 and 27 at 3,072 and 4,096 games. On 50 additional fresh setups against Chosen (100 games), PPO 4,096 went 89–0–11 against 84–2–14 for PPO 2,048, taking 83.2 less damage per game (95% CI −111.9 to −54.6) and finishing 40.3 seconds faster (−52.3 to −29.2). [Fresh Chosen games](figures/data/chosen-followup.csv)

![Active time in rare demonstration states and two-second life-loss rates for imitation, PPO 4,096, and held-out Chosen demonstrations](figures/png/state-coverage-ppo.png)

**Figure 5. Rare-state exposure and two-second life-loss rates after PPO.** Open circles mark imitation, blue dots mark PPO 4,096, and vertical ticks mark held-out Chosen demonstrations across the same 524 matched test games (262 setups) and fixed training bins as Figure 3. Panel (c) uses a shorter horizontal scale (0% to 4%). [Figure 6 in the paper](figures/pdf/state-coverage-ppo.pdf) · [PPO state-coverage script](experiments/imitation-state-coverage-20261205/ppo_coverage.py) · [PPO summary](analysis/results/state-coverage/ppo4096-review.json) · [Protocol](analysis/results/state-coverage/protocol.md)

Using the same 5,440 training games to define rare states, PPO 4,096 lowered active time in rare states from 10.5% to 7.1% across the 524 paired games (change −3.4 percentage points, paired 95% CI −3.8 to −3.0) and from 13.0% to 6.5% across the 300 games against Hard, Extreme, and Chosen (−6.5 points, −7.0 to −6.1), while rising from 5.5% to 8.3% against Weak (+2.8 points, +1.5 to +4.1). Two-second life-loss rates fell from 11.4% to 6.1% after rare states (−5.3 points, −6.2 to −4.4) and from 1.9% to 0.5% after other states (−1.4 points, −1.5 to −1.3). Because the two policies can reach different situations within the same bin, these paired comparisons do not isolate recovery from identical positions or establish what caused the extra wins.

### How did imitation help?

We ran PPO twice more without the penalty for moving away from the imitation policy. After 4,096 training games, PPO won 666 of 700 test games starting from imitation and 12 starting from scratch. With twice as many training games, PPO from scratch won 15. In these runs, learning by imitation first mattered more than keeping the penalty during PPO. [Control runs and results](experiments/ppo-controls-20261216/README.md) · [Game scores](analysis/results/ppo-controls/matches.csv)

## Self-play

Because PPO 4,096 already won 677 of 700 test games against the built-in bots, we first ran two rounds of 256 self-play games (32 iterations each) using the same PPO settings and imitation KL anchor. Round 1 trained against frozen PPO 4,096 to produce **self-play 256**; round 2 trained against frozen self-play 256 to produce **self-play 512**. [Self-play 256 runner](experiments/ppo4096-followup-20261202/selfplay.py) · [Self-play 512 runner](experiments/selfplay-512-20261204/continue.py)

![Self-play direct matches against predecessors and outcomes on the 700 test games, Chosen, and Dummy](figures/png/selfplay-test-games.png)

**Figure 6. Self-play progress.** Panel (a) shows 100 fresh head-to-head games (50 setups from both slots) against the frozen predecessor with paired 95% CIs. Panels (b–d) compare the three policies on the 700 test games and the 100-game Chosen and Dummy subsets.

In two matches of 100 fresh games each, self-play 256 beat PPO 4,096 66–0–34 (95% CI 56 to 75), and self-play 512 beat self-play 256 61–0–39 (52 to 70). Against the built-in bots, test points remained near the ceiling (682.5, 680.5, and 684.0) while margins widened: net damage rose by +25 (95% CI +14 to +37) and +21 (+11 to +31) over PPO 4,096, and stock lead rose by +0.07 (+0.004 to +0.14) and +0.09 (+0.03 to +0.16). [Replay archive and self-play tables](analysis/results/replay-metrics/README.md)

We trained for two more rounds, first against self-play 512 and then against self-play 768. Self-play 1,024 beat self-play 512 directly, scoring 73.5 points in 100 games. We found no clear gain in points against common opponents. Against PPO 4,096 the score rose from 82 to 83.5 on the same 100 new games (change +1.5, 95% CI −8 to +11). Against the bots the score fell from 684 to 681 (−3, 95% CI −12.5 to +6.5) and the lead in lives changed by −0.057 per game (−0.121 to +0.009). [All 1,000 games and paired comparisons](analysis/results/selfplay-1024/README.md)

## How play changed, and where it falls short

PPO concentrated on a smaller set of attacks and picked up weapons more reliably. On the 700 test games, four attack types (neutral light, side light, side air, and ground pound) accounted for 85% of PPO 4,096's attacks, compared with 54% for imitation and 42% for the Chosen reference. On the 70 development games, weapon pickup rate on visits within 100 units rose from 44% under imitation to 58% at PPO 4,096 and 68% at self-play 512.

![Attack-type shares on the 700 test games for imitation, PPO 4,096, and the Chosen reference](figures/png/attack-mix.png)

**Figure 7. Attack distribution on the 700 test games.** PPO 4,096 shifts sharply toward neutral light, side light, side air, and ground pound while rarely using signatures or down air.

Two weaknesses persisted through self-play:

- **Dummy on high platforms.** PPO never trained against Dummy. PPO 4,096 drew 11 of its 100 test games against Dummy at the 480-second limit (self-play 256 drew 13, self-play 512 drew 8, self-play 1,024 drew 6). When Dummy started a life on a high platform and stood still, PPO took 11 of 41 such lives compared with 47 of 51 for the Chosen reference. [Per-life counts](analysis/results/dummy-platforms/dummy-lives.csv)
- **Low-damage stock losses.** Although total lives lost on the 700 test games dropped from 399 at PPO 2,048 to 342 at PPO 4,096, lives lost below 50 damage rose from 63 (16%) to 103 (30%).

## Repository layout and reproduction

| Directory | Contents |
| --- | --- |
| [brawl_lab/](brawl_lab/) | Policy architecture (`state_v6.py`, `state_v5.py`), imitation training (`train_v6.py`, `v6_data.py`), PPO (`ppo_core.py`, `ppo_v6.py`, `ppo_pilot.py`), arena server (`state_play.py`, `state_play_cpu.py`), and replay metrics (`replay_metrics.py`, `fight_events.py`) |
| [analysis/](analysis/) | Statistical evaluation tools (`paired_model_gaps.py`, `win_rate_ranges.py`, `game_rates.py`, `play_style.py`), replay archive builders (`replay_*.py`), and published tables under [analysis/results/](analysis/results/) |
| [figures/](figures/) | Paper figure builder ([build.py](figures/build.py)), TikZ and pgfplots sources ([tex/](figures/tex/)), compiled vector PDFs ([pdf/](figures/pdf/)), README PNGs ([png/](figures/png/)), and the game-state schematic ([game-state/](figures/game-state/)) |
| [experiments/](experiments/) | Frozen evaluation schedules (`size-pilot-20261115/`) and study runners for imitation variants, PPO through 4,096, [PPO controls](experiments/ppo-controls-20261216/README.md), [self-play through 1,024](experiments/selfplay-1024/README.md), the six-policy bank, and rare-state coverage |
| [cloud/](cloud/) | Modal GPU launchers for imitation variants and PPO training |
| [tests/](tests/) | Offline unit tests for v6 models, PPO primitives, replay metrics, and published result checks |

The following commands check the original 4,200 scores, the 3,430 PPO control scores, the 1,000 self-play extension games, and both rare-state comparisons, then rebuild the figures from the included tables.

```sh
uv run pytest
PYTHONPATH=. uv run python experiments/checkpoint-bank-20261205/verify_scores.py
uv run python experiments/ppo-controls-20261216/results.py
uv run python -m analysis.selfplay_1024
uv run python experiments/imitation-state-coverage-20261205/coverage.py --verify
uv run python experiments/imitation-state-coverage-20261205/ppo_coverage.py --verify
uv run --no-project --with numpy --with pymupdf python figures/build.py --png
uv run --no-project --with matplotlib --with numpy python figures/game-state/plot.py
uv run --no-project --with numpy --with matplotlib python -m analysis.replay_figures
uv run --no-project --with numpy python -m analysis.replay_rates study historical teacher
```

Compiling vector PDFs in `figures/build.py` requires [Tectonic](https://tectonic-typesetting.github.io/). Playing new matches, training policies, or re-extracting raw replay archives requires the private game environment, model weights, and recordings, which are kept separately.
