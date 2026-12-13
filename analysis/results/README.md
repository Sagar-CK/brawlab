# Evaluation results

This analysis compares imitation, PPO 2,048 and PPO 4,096. The [six-policy results](checkpoint-bank/README.md) also include PPO 3,072 and both self-play checkpoints.

The [full replay analysis](replay-metrics/README.md) extends these comparisons to the imitation variants, later PPO and self-play checkpoints, training rollouts, and results by stage.

## Setup

- **Game:** one match between a policy (our trained model) and a built-in bot.
- **Points:** a win is 1, a draw is 0.5 and a loss is 0.
- **Damage dealt:** damage the policy does to the bot.
- **Damage taken:** damage the bot does to the policy.
- **Net damage:** damage dealt minus damage taken. Higher is usually better.
- **Two fighter slots:** a match has two sides, slot 0 and slot 1. Each setup is played twice, with the policy and the bot swapping sides (and so characters). This keeps either one from gaining an unfair advantage from its character or starting position.
- **Setup:** a fixed stage, pair of characters, bot level and game seed (a number that controls the game's randomness; every policy gets the same number, so the comparison is fair). There are 50 setups at each bot level.
- **7 bot levels, from easiest to hardest:** Dummy, Weak, Easy, Medium, Hard, Extreme and Chosen.
- **Why 700 games:** 7 bot levels × 50 setups × 2 fighter slots = 700 games per policy, so the most a policy can score is 700 points.

## In short

- **Starting point:** the imitation policy, which only learned by copying the strongest bot, scored **368 of 700 points**.
- **After 2,048 PPO games** (learning by playing), it scored **668 of 700**. This is a very large improvement, mostly against the four hardest bots, Medium to Chosen.
- After 4,096 PPO games, the policy scored **682.5 of 700**, up 14.5 points from PPO 2,048.
- **How PPO 4,096 plays compared with PPO 2,048:** its games are shorter on average, and it takes less damage.
  - **Against Weak, Easy and Medium:** its games end sooner and it also deals less damage. Its net damage (dealt minus taken) is lower, but it still scores as many points or more.
  - **Against Hard, Extreme and Chosen:** it takes much less damage, so its net damage is higher. This is clear only for Extreme.
- **During training** (70 development games, section 5): net damage improved first, clear by 128 PPO games. Points followed, clear by 256.
- All of this comes from **one training run**.

## What was compared

| Policy | How it was trained |
| --- | --- |
| **Imitation** | Four hours learning to copy Chosen, the strongest built-in bot |
| **PPO 2,048** | Imitation, then 2,048 training games against the Medium to Chosen bots |
| **PPO 4,096** | The same, continued to 4,096 training games |

| Test set | Games per policy | Policies |
| --- | ---: | --- |
| **Bank**: 7 bot levels × 50 setups × 2 slots | 700 | All three |
| **Fresh Chosen**: 50 new setups × 2 slots, against Chosen only | 100 | PPO 2,048 and PPO 4,096 |
| **Development**: 7 bot levels × 5 setups × 2 slots | 70 | Imitation and PPO after 32, 128, 256, 512, 1,024 and 2,048 training games |

## How to read the numbers

- **Stock margin:** each fighter starts with 3 lives (stocks). Stock margin is the lives the policy takes from the bot minus the lives it loses, per game.
- **Per game:** damage and stock margin are averages over games. Points are totals.
- Brackets give the middle 95% of paired differences across resampled setups. Both fighter slots and both policies stay together. For PPO 4,096 versus PPO 2,048, this analysis gives +14.5 match points (+3.0 to +26.5).

## 1. Overall results (bank)

| Policy | Wins–draws–losses | Points / 700 | 95% range |
| --- | ---: | ---: | ---: |
| Imitation | 361–14–325 | 368.0 | 358.0 to 377.5 |
| PPO 2,048 | 663–10–27 | 668.0 | 657.5 to 678.0 |
| PPO 4,096 | 677–11–12 | 682.5 | 675.0 to 689.5 |

| Comparison | Points | Net damage per game | Stock margin per game |
| --- | ---: | ---: | ---: |
| Imitation → PPO 2,048 | **+300** | +383.1 | +2.24 |
| PPO 2,048 → PPO 4,096 | **+14.5** | −4.9 | +0.11 |

PPO 4,096 scores a little higher, but its overall net damage is not clearly different. Section 3 explains why.

## 2. Results by bot level (bank)

Points out of 100 (each bot has 50 setups × 2 slots = 100 games; the 7 bots add up to 700):

| Bot | Imitation | PPO 2,048 | PPO 4,096 |
| --- | ---: | ---: | ---: |
| Dummy | 95.0 | 95.5 | 93.5 |
| Weak | 100.0 | 100.0 | 100.0 |
| Easy | 96.5 | 100.0 | 100.0 |
| Medium | 74.0 | 97.0 | 99.0 |
| Hard | 1.0 | 93.0 | 99.0 |
| Extreme | 1.5 | 96.5 | 95.0 |
| Chosen | 0.0 | 86.0 | 96.0 |

How to read these two tables:

- Each number is the later policy minus the earlier one.
- **+** means the later policy does **better** on that measure, and **−** means it does **worse**. For all three measures, higher is better.
- Points are the total change over 100 games. Net damage and stock margin are per game.

**Imitation → PPO 2,048**

Bold entries pass the paired test at 5% after Holm correction across seven bots and three measures. The test swaps the two policies’ results together for each setup.

| Bot | Points / 100 | Net damage | Stock margin |
| --- | ---: | ---: | ---: |
| Dummy | +0.5 | −25.3 | −0.22 |
| Weak | 0.0 | **+60.2** | **+0.22** |
| Easy | +3.5 | **+159.1** | **+0.79** |
| Medium | **+23.0** | **+368.1** | **+1.91** |
| Hard | **+92.0** | **+713.9** | **+4.35** |
| Extreme | **+95.0** | **+733.3** | **+4.44** |
| Chosen | **+86.0** | **+672.7** | **+4.21** |

Medium, Hard, Extreme and Chosen improve clearly in points, net damage and stock margin. At Weak and Easy, points were already near the maximum, but net damage and stock margin improve clearly. Nothing clear changes at Dummy.

**PPO 2,048 → PPO 4,096**

| Bot | Points / 100 | Net damage | Stock margin |
| --- | ---: | ---: | ---: |
| Dummy | −2.0 | −1.8 | −0.07 |
| Weak | 0.0 | **−67.5** | −0.07 |
| Easy | 0.0 | **−67.1** | −0.13 |
| Medium | +2.0 | **−54.9** | +0.01 |
| Hard | +6.0 | +50.6 | **+0.52** |
| Extreme | −1.5 | **+55.3** | +0.17 |
| Chosen | +10.0 | +50.8 | +0.36 |

The largest point gains were against Chosen (+10) and Hard (+6). All seven adjusted p-values for match points exceeded 0.05.

**A small step back at Dummy.** This is the one place where PPO 4,096 does clearly worse than imitation:

- **Net damage:** 98.1 per game, against 125.2 for imitation.
- **Games that hit the 480-second time limit:** 34 of 100, against 11 for imitation.
- PPO never trained against Dummy, the easiest bot.

## 3. Why can points rise while net damage falls?

Average per game on the bank, for each policy:

- **Damage dealt:** damage the policy does to the bot.
- **Damage taken:** damage the bot does to the policy.
- **Net damage:** damage dealt minus damage taken.
- **Seconds:** how long the game lasts.
- **Damage dealt per minute:** how fast the policy does damage.

**PPO 2,048**

| Bot | Damage dealt | Damage taken | Net damage | Seconds | Damage dealt per minute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weak | 470.9 | 24.1 | 446.8 | 106.6 | 265.1 |
| Easy | 485.3 | 39.6 | 445.7 | 111.3 | 261.6 |
| Medium | 597.7 | 80.7 | 517.0 | 144.2 | 248.6 |
| Hard | 613.2 | 279.3 | 333.9 | 192.6 | 191.0 |
| Extreme | 599.4 | 279.5 | 319.9 | 203.4 | 176.8 |
| Chosen | 567.0 | 349.3 | 217.7 | 179.2 | 189.8 |

**PPO 4,096**

| Bot | Damage dealt | Damage taken | Net damage | Seconds | Damage dealt per minute |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weak | 397.5 | 18.3 | 379.2 | 84.8 | 281.4 |
| Easy | 406.8 | 28.3 | 378.6 | 88.4 | 276.1 |
| Medium | 525.6 | 63.5 | 462.1 | 118.7 | 265.7 |
| Hard | 582.9 | 198.4 | 384.5 | 156.1 | 224.1 |
| Extreme | 597.6 | 222.4 | 375.2 | 175.1 | 204.8 |
| Chosen | 567.5 | 299.0 | 268.5 | 157.6 | 216.1 |

Comparing the two tables:

- **Weak, Easy, Medium:** PPO 4,096's net damage is lower, but not because its damage taken went up.
  - Its games are shorter (Weak: 84.8 s against 106.6 s).
  - Its damage dealt is lower (Weak: 397.5 against 470.9), which fits the shorter games.
  - Its damage dealt per minute is higher (Weak: 281.4 against 265.1).
  - Its damage taken is lower (Weak: 18.3 against 24.1).
- **Hard, Extreme, Chosen:** PPO 4,096's net damage is higher, mainly because its damage taken is much lower.
  - Its games are shorter (Hard: 156.1 s against 192.6 s).
  - Its damage dealt is about the same or a little lower (Hard: 582.9 against 613.2).
  - Its damage dealt per minute is higher (Hard: 224.1 against 191.0).
  - Its damage taken is much lower (Hard: 198.4 against 279.3).
- **Dummy** is left out of the tables because none of these changes is clear there.

Over all 700 games, PPO 4,096's average net damage is almost the same as PPO 2,048's (335.2 against 340.1). Its lower net damage against Weak, Easy and Medium and its higher net damage against Hard, Extreme and Chosen nearly cancel out.

Of the 700 matched games (same setup and slot), both policies won 647. PPO 4,096 was faster in 457 of those, by 23.7 seconds on average over all 647. Points and net damage moved in opposite directions in only 6 of the 700 games.

## 4. Fresh Chosen games

These are 50 new setups against Chosen, each played from both slots: 50 × 2 = 100 games per policy. Because the setups are new, they are a separate check on PPO 2,048 → PPO 4,096.

Change is PPO 4,096 minus PPO 2,048, with a paired 95% bootstrap interval. Points are totals over 100 games. The other measures are per-game averages.

| Measure | PPO 2,048 | PPO 4,096 | Change |
| --- | ---: | ---: | ---: |
| Wins–draws–losses | 84–2–14 | 89–0–11 | |
| Points / 100 | 85 | 89 | +4 (−6 to +14) |
| Net damage | 216.2 | 275.6 | **+59.3** (+23.5 to +94.3) |
| Stock margin | 1.27 | 1.73 | **+0.46** (+0.15 to +0.78) |
| Damage taken | 359.7 | 276.5 | −83.2 (−111.9 to −54.8) |
| Seconds | 195.3 | 155.0 | −40.3 (−52.2 to −29.3) |

The Chosen games from the seven-bot test show a similar pattern.

- **Damage taken:** lower for PPO 4,096 in both (bank: 299.0 against 349.3; fresh: 276.5 against 359.7).
- **Seconds:** shorter games for PPO 4,096 in both (bank: 157.6 against 179.2; fresh: 155.0 against 195.3).
- Match points rose from 86 to 96 on the seven-bot test and from 85 to 89 on the fresh Chosen setups.

## 5. PPO checkpoints (development games)

A checkpoint is the policy saved at one point during PPO training. Here we follow imitation and six checkpoints, from 32 to 2,048 training games. Each played the same 70 development games: 7 bot levels × 5 setups × 2 slots. These are fewer games than the bank, so the numbers are less precise.

**Points out of 70, and out of 10 for each bot:**

| Checkpoint | Total / 70 | Dummy | Weak | Easy | Medium | Hard | Extreme | Chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Imitation | 38.5 | 9 | 10 | 10 | 9.5 | 0 | 0 | 0 |
| PPO 32 | 38 | 10 | 10 | 9 | 8 | 0 | 1 | 0 |
| PPO 128 | 40.5 | 10 | 10 | 10 | 9.5 | 0 | 1 | 0 |
| PPO 256 | 45 | 10 | 10 | 10 | 10 | 2 | 2 | 1 |
| PPO 512 | 50 | 10 | 10 | 10 | 10 | 5 | 3 | 2 |
| PPO 1,024 | 60 | 10 | 10 | 10 | 10 | 8 | 6 | 6 |
| PPO 2,048 | 67 | 10 | 10 | 10 | 10 | 9 | 9 | 9 |

**Damage and game length, average per game over all 70 games:**

| Checkpoint | Damage dealt | Damage taken | Net damage | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Imitation | 315.3 | 326.7 | −11.4 | 213.0 |
| PPO 32 | 327.7 | 330.5 | −2.8 | 208.0 |
| PPO 128 | 356.9 | 324.1 | 32.8 | 207.7 |
| PPO 256 | 405.3 | 297.4 | 107.9 | 209.7 |
| PPO 512 | 440.0 | 256.3 | 183.7 | 207.6 |
| PPO 1,024 | 487.3 | 221.3 | 266.0 | 190.7 |
| PPO 2,048 | 512.0 | 157.2 | 354.8 | 167.0 |

What changes as training goes on (each checkpoint compared with imitation, over all 70 games):

- **Net damage improves first.** It is clearly higher than imitation's from 128 training games.
- **Points follow.** They are clearly higher from 256 training games. The gain comes from Hard, Extreme and Chosen, which go from 0 points to 9 out of 10 each. The easier bots were already near full points.
- **Damage dealt rises first, then damage taken falls.** At 128 games the policy deals more damage but takes about the same. From 256 games it also takes clearly less.
- **Games get shorter only late.** Game length is clearly shorter only at 2,048 games.

Each difficulty has five development setups. We ran the paired test on the full 70 games and report the per-bot scores descriptively.

## 6. Other measures (bank)

Points alone cannot tell apart how a policy wins. These measures look at that:

| Measure | Meaning |
| --- | --- |
| Time-limit rate | Share of games that reach the 480-second limit |
| Clean-win rate | Share of games won without losing a single life |
| Close-game rate | Share of games that end with the two fighters at most one life apart, draws included. This is the same definition as in the [replay analysis](replay-metrics/README.md) |
| Damage per kill | Total damage dealt divided by opponent lives taken |
| Slot gap | Points per game from slot 0 minus slot 1. Near 0 means it plays both sides equally well |
| Decision time | Median time to choose a move, in milliseconds |

Over all 700 games, with 95% ranges in brackets:

| Measure | Imitation | PPO 2,048 | PPO 4,096 |
| --- | ---: | ---: | ---: |
| Time-limit rate | 4% (2 to 5) | 5% (3 to 7) | 5% (3 to 7) |
| Clean-win rate | 28% (25 to 30) | 60% (58 to 63) | 61% (58 to 64) |
| Close-game rate | 16% (13 to 19) | 18% (15 to 21) | 13% (10 to 15) |
| Damage per kill | 169 (162 to 176) | 172 (168 to 176) | 158 (154 to 161) |
| Slot gap | −0.00 (−0.03 to +0.03) | −0.02 (−0.05 to +0.01) | +0.01 (−0.01 to +0.03) |
| Decision time (ms) | 8.4 | 8.8 | 8.0\* |

Against the three hardest bots:

| Measure | Bot | Imitation | PPO 2,048 | PPO 4,096 |
| --- | --- | ---: | ---: | ---: |
| Clean-win rate | Hard | 0% | 29% | 44% |
| | Extreme | 0% | 27% | 38% |
| | Chosen | 0% | 12% | 18% |
| Close-game rate | Hard | 6% | 28% | 7% |
| | Extreme | 11% | 25% | 16% |
| | Chosen | 3% | 38% | 34% |

What this shows:

- **PPO wins more cleanly.** Against Hard, Extreme and Chosen, PPO 4,096 wins more games without losing a life than PPO 2,048, and fewer of its games are close. This fits its lower damage taken (section 3).
- PPO 4,096 dealt 158 damage per opponent life taken, compared with 172 for PPO 2,048.
- **Time-limit games are almost all at Dummy.** 11 of 100 for imitation, 32 for PPO 2,048 and 34 for PPO 4,096. Elsewhere they are rare.
- **No policy depends on one slot.** Every slot gap over all 700 games is close to 0.

\* The bank file for PPO 4,096 has no decision times, so this value comes from the same games in the replay analysis ([`games.csv.gz`](replay-metrics/games.csv.gz)): the median over its 700 bank games, as for the other two.

These intervals summarize each policy separately. The `game_rates.json` files give the same measures for the fresh Chosen games and development checkpoints.

## 7. Self-destructs, move variety and weapon pickups

These use the per-game attack, weapon-visit, and low-damage-loss counts in the [replay archive](replay-metrics/README.md#how-did-their-moves-change) ([`games.csv.gz`](replay-metrics/games.csv.gz) and [`study-events.csv.gz`](replay-metrics/study-events.csv.gz)), which also extend these counts to fresh Chosen games, later PPO checkpoints and both self-play endpoints.

| Measure | Meaning |
| --- | --- |
| Self-destruct | A life lost with under 50 damage, a proxy for a fall or failed recovery |
| Self-destruct share | Self-destructs out of all lives lost |
| Self-destructs per game | Average number of self-destructs in one game |
| Move variety | How many of the 10 attack types it really uses (1 to 10) |
| Weapon pickup rate | Share of times near a weapon that it picks it up |

**Bank, all 700 games** (95% ranges in brackets):

| Measure | Imitation | PPO 2,048 | PPO 4,096 |
| --- | ---: | ---: | ---: |
| Lives lost | 1,206 | 399 | 342 |
| Self-destructs | 109 | 63 | 103 |
| Self-destruct share | 9% (7 to 11) | 16% (12 to 19) | 30% (25 to 35) |
| Self-destructs per game | 0.16 (0.12 to 0.19) | 0.09 (0.07 to 0.11) | 0.15 (0.12 to 0.18) |
| Move variety (of 10) | 7.9 (7.8 to 8.0) | 5.4 (5.3 to 5.5) | 5.9 (5.8 to 5.9) |
| Weapon pickup rate | 47% (45 to 50) | 46% (42 to 49) | 59% (56 to 62) |

**How many of the lives lost against each bot were self-destructs:**

Each cell is self-destructs out of all lives the policy lost against that bot, over 100 games. Against Easy, PPO 4,096 lost all 23 lives below 50 damage. Against Hard, 12 of 64 losses met that threshold. An opponent can also cause a knockout at low damage.

| Bot | Imitation | PPO 2,048 | PPO 4,096 |
| --- | ---: | ---: | ---: |
| Dummy | 22 of 22 | 4 of 4 | 8 of 8 |
| Weak | 20 of 31 | 9 of 10 | 17 of 17 |
| Easy | 11 of 83 | 9 of 10 | 23 of 23 |
| Medium | 17 of 174 | 10 of 23 | 18 of 24 |
| Hard | 18 of 298 | 13 of 107 | 12 of 64 |
| Extreme | 14 of 298 | 7 of 101 | 13 of 85 |
| Chosen | 7 of 300 | 11 of 144 | 12 of 121 |

What this shows:

- Against Weak and Easy, every life PPO 4,096 lost ended below 50 damage. Against Medium, 18 of 24 losses met that threshold.
- **PPO 4,096 self-destructs more than PPO 2,048:** 103 times against 63, about as often per game as imitation. It loses fewer lives overall, so the share rises to 30%.
- **PPO uses fewer kinds of attack.** Imitation spreads its attacks over about 8 types, PPO over about 5 to 6. PPO does not spam a single move: its most used attack, neutral light, is 39% of attacks for PPO 2,048 and 32% for PPO 4,096 (imitation: 28%).
- **PPO 4,096 picks up weapons more often:** 59% of visits, against 46 to 47% for the other two. It has the highest rate at every bot level, and the gap is largest against Hard (63% against 40 to 43%).

**PPO and self-play checkpoints on the 70 development games**

| Checkpoint | Self-destruct share | Self-destructs per game | Move variety | Weapon pickup rate |
| --- | ---: | ---: | ---: | ---: |
| Imitation | 7% (8 of 116) | 0.11 | 7.9 | 44% |
| PPO 32 | 10% (12 of 119) | 0.17 | 8.2 | 51% |
| PPO 128 | 7% (7 of 107) | 0.10 | 8.0 | 49% |
| PPO 256 | 10% (10 of 96) | 0.14 | 7.6 | 44% |
| PPO 512 | 8% (6 of 78) | 0.09 | 6.4 | 53% |
| PPO 1,024 | 7% (4 of 61) | 0.06 | 5.9 | 56% |
| PPO 2,048 | 7% (3 of 43) | 0.04 | 5.5 | 55% |
| PPO 3,072 | 9% (3 of 33) | 0.04 | 5.6 | 57% |
| PPO 4,096 | 21% (7 of 34) | 0.10 | 6.0 | 58% |
| Self-play 256 | 27% (9 of 33) | 0.13 | 5.5 | 63% |
| Self-play 512 | 19% (7 of 37) | 0.10 | 5.6 | 68% |

- **Move variety drops after 256 training games**, from about 8 to 5.5, at the same time as points rise (section 5). The policy settles on the attacks that work.
- Self-destructs are too few here (3 to 12 per checkpoint) to show a trend.

The [setup-paired changes](replay-metrics/paired-rates.csv) give 95% intervals for differences between successive checkpoints.

## Files and how to reproduce

The exact numbers are in [`data/`](data/), one folder per test set:

| Folder | Test set |
| --- | --- |
| [`data/bank/`](data/bank/) | 700-game bank: imitation, PPO 2,048 and PPO 4,096 |
| [`data/chosen/`](data/chosen/) | Fresh Chosen games: PPO 2,048 and PPO 4,096 |
| [`data/ppo-checkpoints/`](data/ppo-checkpoints/) | 70 development games: imitation and PPO after 32 to 2,048 training games |

Each folder has one file per script:

| File | Made by |
| --- | --- |
| `win_rate_ranges.json` | [win_rate_ranges.py](../win_rate_ranges.py) |
| `paired_model_gaps.json` | [paired_model_gaps.py](../paired_model_gaps.py) |
| `damage_vs_points.json` | [damage_vs_points.py](../damage_vs_points.py) |
| `game_rates.json` | [game_rates.py](../game_rates.py) |
| `play_style.json` | [play_style.py](../play_style.py), for the bank and checkpoints only |

Run from the repo root in bash or zsh:

```sh
D=analysis/results/data
B=analysis/results/checkpoint-bank/matches.csv
R=analysis/results/replay-metrics
run() { uv run --no-project --with numpy python analysis/$1.py "${@:3}" --out $D/$2/$1.json; }

BANK=(imitation=$B@imitation ppo2048=$B@ppo2048 ppo4096=$B@ppo4096)
CHOSEN=(ppo2048=figures/data/chosen-followup.csv@2048
        ppo4096=figures/data/chosen-followup.csv@4096)
C=figures/data/ppo-development.csv
CHECKPOINTS=(imitation=$C@0 ppo32=$C@32 ppo128=$C@128 ppo256=$C@256
             ppo512=$C@512 ppo1024=$C@1024 ppo2048=$C@2048)

for s in win_rate_ranges paired_model_gaps damage_vs_points game_rates; do
  pairs=--all-pairs
  case $s in win_rate_ranges|game_rates) pairs= ;; esac
  run $s bank "${BANK[@]}" $pairs
  run $s chosen "${CHOSEN[@]}"
  run $s ppo-checkpoints "${CHECKPOINTS[@]}"
done

run play_style bank --games $R/games.csv.gz --events $R/study-events.csv.gz \
  --suite "700-game bank" \
  imitation=w256-h32-entity-s101-4h ppo2048=ppo2048 ppo4096=ppo4096
run play_style ppo-checkpoints --games $R/games.csv.gz --events $R/study-events.csv.gz \
  --suite development \
  imitation=w256-h32-entity-s101-4h ppo32=ppo32 ppo128=ppo128 \
  ppo256=ppo256 ppo512=ppo512 ppo1024=ppo1024 ppo2048=ppo2048
```
