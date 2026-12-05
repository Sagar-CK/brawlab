# How did the fights change?

On the same 700 matchups, four-hour imitation won without losing a life 194 times. PPO did so 422 times after 2,048 training games and 426 times after 4,096. Most of the change on the last doubling was in how games ended. Close finishes fell from 125 to 90, and the average game was 23.4 seconds shorter (paired 95% interval 19.0 to 27.8 seconds shorter). The earlier pair played the original held-out test. PPO 4,096 played it after the bank reopened.

![Clean wins, close finishes and game time for imitation and two PPO checkpoints](bank-finishes.png)

A clean win is a win with zero lives lost. A close game ends with the two fighters at most one life apart. Both rates divide by **all games**, including draws and games decided at the time limit. A 1–0 win at the time limit can be both. From PPO 2,048 to 4,096, clean wins changed by +0.6 percentage points (95% interval −3.1 to +4.1) and close games by −5.0 points (−7.9 to −2.0). [Vector figure](bank-finishes.pdf) · [Paired differences](paired-changes.csv)

## What changed across checkpoints?

![Nine measures on the same 70 development games from imitation through both self-play checkpoints](development-profile.png)

Every point uses the same five setups per difficulty, played from both slots. The grey point is four-hour imitation. Blue labels count PPO training games against bots, and SP labels count additional games against a frozen opponent. The last three policies won 67, 69 and 67 of 70. Against their respective predecessors in fresh head-to-head games, self-play 256 won 66 of 100 and self-play 512 won 61 of 100. Each head-to-head comparison used its own 50 setups. [Vector figure](development-profile.pdf) · [All policy and opponent summaries](summary.csv)

![Clean wins, net damage and decision time for nine imitation variants](imitation-variants.png)

Each row uses the same 70 development games. Width is the number of features in a hidden layer. The history window is measured in game ticks, 16 ms apart. The highlighted model was the starting point for PPO. The wider pilot, confirmation study and built-in Chosen reference also have their own rows in the tables. [Vector figure](imitation-variants.pdf)

![Wins for imitation, PPO 2048 and PPO 4096 on all thirteen stages](bank-stages.png)

The number beside a stage is its games per policy. Each policy faced the same fighters, seeds, bot levels and slots on that stage. The mix differs across stages. The tables retain the original stage IDs and give every measure by stage as well as by opponent. [Vector figure](bank-stages.pdf) · [LaTeX figures and captions](figures.tex)

## Which games are counted?

| Recordings | Contents | Files |
| --- | --- | --- |
| 7,660 evaluation games | Width pilot (2,800), width confirmation (1,050), development (1,190 additional games), seven-difficulty bank (2,100), fresh Chosen (200), two head-to-heads (200), platform Dummy and transfer Chosen (120) | [Per game](games.csv.gz) · [Summary](summary.csv) |
| 4,608 training games | 512 bot-training rounds and 64 self-play rounds, eight games per round | Same files, filter `phase=training` |
| 32,417 imitation training recordings | 37,890 eligible Chosen perspectives in the frozen training split. A Chosen-versus-Chosen game supplies both views. Each source file was checked against its contracted SHA-256. | [Teacher views](demonstrations.csv.gz) · [Teacher summaries](demonstration-summary.csv) |
| 40,300 earlier completed games | Historical arena evaluations, DAgger data collection and earlier PPO play. Each row identifies the original study and report. The earlier evaluators used different play and acceptance rules. | [Per game](historical-games.csv.gz) · [Summary](historical-summary.csv) · [Exclusions](historical-exclusions.csv) |

The first two rows share one file with one row per distinct recording. The summary also gives a development view of the 70 matching games for each of three width-confirmation arms. Those 210 games appear once each in the per-game file. The 70-game development set, the 700-game bank, and the head-to-heads answer different questions. Fresh duels label the opposing checkpoint. Self-play has endpoint results on development and the small transfer suites. The 700-game bank covers imitation and the two PPO checkpoints.

`setup_id` and `slot` identify paired fixtures within a suite. The historical evaluator did not always record both fields. `recording` and `source` locate the original game. In training, `round` counts the eight-game rollout that **precedes** its policy update. For example, self-play round 33 used the sealed 256-game learner against frozen self-play 256. Repeated training epochs on an imitation recording contribute one teacher view per eligible fighter. The demonstration table records the winner named by the game when unique and scores eliminations and stock margins by the same rule as the arena. The contracted examples carry no learned-policy timing.

## Reading the measurements

- Damage dealt and taken sum positive changes to each fighter’s damage after the match starts. Net damage is dealt minus taken. The stock margin is opponent lives lost minus the policy’s lives lost. Game length uses the recorded game clock, in seconds.
- Decision time is measured by the policy server. Each replay records its median and, where available, its 95th-percentile decision time in milliseconds. The summaries average each statistic over timed games and include the observed counts in the corresponding `_n` columns. All 11,218 learned-policy games in the main table have median timing. The 1,050 built-in Chosen reference games have none. Hardware, concurrency and runner versions varied. These times describe the actual runs.
- Rates in CSV files are fractions. The figures convert them to percentages. The summary gives total match points (one for a win, half for a draw) and per-game means for the other measures.
- Each paired interval uses 20,000 resamples of setups within bot difficulty, keeping both fighter slots and both policies together. The difference is later minus earlier, per game. These exploratory 95% intervals describe variation across fixtures for the recorded training run. They are unadjusted for comparisons across metrics. [Rohith's matched-bank analysis and per-bot correction](../README.md)

## Reproduction

From the repository root, redraw all four figures and recompute the paired intervals from the published tables.

```sh
uv run --no-project --with numpy --with matplotlib python -m analysis.replay_figures
```

To rebuild the source tables, point both commands at the checkout containing the private `runs/` and `data/state/collector-v3/` archives and the original training contract in `experiments/size-pilot-20261115/`.

```sh
uv run --no-project --with numpy python -m analysis.replay_archive --archive-root /path/to/archive
uv run --no-project --with numpy python -m analysis.replay_demonstrations --archive-root /path/to/archive
```
