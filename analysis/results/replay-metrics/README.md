# How did the fights change?

On the same 700 matchups, four-hour imitation won without losing a life 194 times. PPO did so 422 times after 2,048 training games and 426 times after 4,096. Most of the change on the last doubling was in how games ended. Close finishes fell from 125 to 90, and the average game was 23.4 seconds shorter (paired 95% interval 19.1 to 27.9 seconds shorter). The [six-policy test results](../checkpoint-bank/README.md) also include PPO 3,072 and self-play 256 and 512. The [extension](../selfplay-1024/README.md) covers the next 512 training games and 1,000 evaluation games separately.

![Clean wins, close finishes and game time for imitation and two PPO checkpoints](bank-finishes.png)

A clean win is a win with zero lives lost. A close game ends with the two fighters at most one life apart. Both rates divide by **all games**, including draws and games decided at the time limit. A 1–0 win at the time limit can be both. From PPO 2,048 to 4,096, clean wins changed by +0.6 percentage points (95% interval −3.0 to +4.1) and close games by −5.0 points (−7.9 to −2.1). [Vector figure](bank-finishes.pdf) · [Paired differences](paired-changes.csv)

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

The first two rows share one file with one row per distinct recording. The summary also gives a development view of the 70 matching games for each of three width-confirmation arms. Those 210 games appear once each in the per-game file. The replay archive above includes 700 test games each for imitation, PPO 2,048 and PPO 4,096. The [complete test table](../checkpoint-bank/matches.csv) adds 700 games each for PPO 3,072 and the two self-play policies. Its 4,200 rows include the original 2,100.

`setup_id` and `slot` identify paired fixtures within a suite. The historical evaluator did not always record both fields. `recording` and `source` locate the original game. In training, `round` counts the eight-game rollout that **precedes** its policy update. For example, self-play round 33 used the sealed 256-game learner against frozen self-play 256. Repeated training epochs on an imitation recording contribute one teacher view per eligible fighter. The demonstration table records the winner named by the game when unique and scores eliminations and stock margins by the same rule as the arena. The contracted examples carry no learned-policy timing.

## How did their moves change?

![Shares of low-damage losses, effective attack types and weapon pickups on the same 70 games for imitation, eight PPO checkpoints and two self-play checkpoints](development-style.png)

On the same 70 development games, four-hour imitation used the equivalent of 7.9 equally frequent attack types. PPO 4,096 used 6.0, self-play 256 used 5.5 and self-play 512 used 5.6. Weapon pickups rose from 44% of visits for imitation to 58%, 63% and 68% respectively. From self-play 256 to 512 the pickup rate changed by 5.7 percentage points (paired 95% interval −7.6 to +21.0). [Vector figure](development-style.pdf) · [Paired changes](paired-rates.csv)

| Frozen checkpoint | Fresh duel against its predecessor, W/D/L | Development, points / 70 | Test, points / 700 | Platform Dummy, W/D/L | Chosen, W/D/L |
| --- | --- | ---: | ---: | --- | --- |
| PPO 4,096 | | 67 | 682.5 | 16/4/0 | 18/0/2 |
| Self-play 256 | 66/0/34 against PPO 4,096 | 69 | 680.5 | 16/4/0 | 20/0/0 |
| Self-play 512 | 61/0/39 against self-play 256 | 67 | 684 | 16/4/0 | 20/0/0 |

Each fresh duel used 50 new setups played from both slots. The challengers’ win rates were 66% (95% interval 56–75%) and 61% (52–70%). The last two columns use ten matched setups per bot, played from both slots. Each checkpoint played the same 70 development fixtures. [Fresh duel scores, damage and stock margins](fresh-duels.csv) · [Matched bot results](summary.csv) · [Paired changes in match points, stocks and damage](paired-changes.csv)

| Archive | Replay event counts | Rates by study, policy, stage and opponent |
| --- | --- | --- |
| Main studies, including PPO and self-play training rounds | [12,268 games](study-events.csv.gz) | [Study rates](study-rates.csv) |
| Earlier evaluations, PPO and DAgger collection | [40,300 games](historical-events.csv.gz) | [Earlier study rates](historical-rates.csv) |
| Imitation demonstrations | [37,890 fighter views](teacher-events.csv.gz) | [Teacher rates](teacher-rates.csv) |

Join each event table to its game table by recording name. Teacher views also require the fighter slot. All main study games and teacher views have attack and pickup counts. Of the 40,300 earlier games, 39,993 have the attack and weapon fields. The other 307 still have scores, damage and low-damage losses. Blank measures have missing inputs or a zero denominator.

- A low-damage loss is a life lost with less than 50 damage shortly before the knockout. The `self_destruct_share` column divides these by lives lost. A hit can knock a fighter out at low damage.
- Move variety is the effective number of attack types. A fighter splitting its attacks evenly between two types scores 2. The ten per-game counts include unclassified moves under `other`.
- A weapon visit ends when a living, unarmed fighter leaves pickup range or acquires an item. A confirmed pickup matches the nearby weapon by identity. Pickup rate divides these pickups by completed visits.
- Damage per knockout divides total damage dealt by opponent lives taken. The time-limit rate counts games that reached 480 game seconds. Slot gap is the mean point difference between slot 0 and slot 1 on complete paired setups.
- In the rate tables, `match_points` is per game. `decision_ms` is the median of the per-game median decision times when every game in the group has timing. The older `summary.csv` uses an average of per-game medians and reports total match points.

## Reading the measurements

- Damage dealt and taken sum positive changes to each fighter’s damage after the match starts. Net damage is dealt minus taken. The stock margin is opponent lives lost minus the policy’s lives lost. Game length uses the recorded game clock, in seconds.
- Decision time is measured by the policy server. Each replay records its median and, where available, its 95th-percentile decision time in milliseconds. The summaries average each statistic over timed games and include the observed counts in the corresponding `_n` columns. All 11,218 learned-policy games in the main table have median timing. The 1,050 built-in Chosen reference games have none. Hardware, concurrency and runner versions varied. These times describe the actual runs.
- Rates in CSV files are fractions. The figures convert them to percentages. The summary gives total match points (one for a win, half for a draw) and per-game means for the other measures.
- Each paired interval uses 50,000 resamples of setups within bot difficulty, keeping both fighter slots and both policies together. The difference is later minus earlier, per game. Each 95% interval describes one metric across setups from the recorded training run. [Rohith's matched-bank analysis and per-bot correction](../README.md)

## Reproduction

From the repository root, redraw the figures and recompute the paired intervals from the published tables.

```sh
uv run --no-project --with numpy --with matplotlib python -m analysis.replay_figures
uv run --no-project --with numpy python -m analysis.replay_rates study historical teacher
uv run --no-project --with numpy --with matplotlib python -m analysis.replay_rate_figure
```

To rebuild the source tables, point both commands at the checkout containing the private `runs/` and `data/state/collector-v3/` archives and the original training contract in `experiments/size-pilot-20261115/`.

```sh
uv run --no-project --with numpy python -m analysis.replay_archive --archive-root /path/to/archive
uv run --no-project --with numpy python -m analysis.replay_demonstrations --archive-root /path/to/archive
```

To extract attack and pickup events again from private recordings, run this after building the three game tables. The scratch directory stores completed batches so the extractor can resume.

```sh
for dataset in study historical teacher; do
  uv run --no-project --with numpy python -m analysis.replay_events "$dataset" --archive-root /path/to/archive --cache /path/to/scratch
done
```
