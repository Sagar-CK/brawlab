# Brawl Lab

Petra is airborne over the left edge of the stage. Lin Fei is above her, already carrying a weapon. Another weapon sits across the platform. Which button should Petra press next?

![A Brawlhalla match beside the recorded positions of Petra, Lin Fei, the platforms and a weapon pickup](docs/figures/game-state/game-state.png)

**Figure 1. One decision, 31 seconds into a match.** The arrows trace half a second of recorded movement behind each schematic fighter. The ring marks the 100-unit radius used in our weapon-pickup analysis. Playing Petra after 1,024 training games, the model pressed **Right**. [Recorded state and action](docs/figures/game-state/snapshot.json)

In Brawlhalla, taking damage makes the next hit send a fighter farther. Crossing the arena boundary costs a life. We trained a **policy**, a model that chooses buttons every 16 milliseconds from the last 32 ticks of game state. It can read both fighters’ positions, velocities, damage, weapons and recent controls, as well as loose items and the shape of the stage.

We first trained the policy for four hours to imitate the strongest built-in bot, Chosen. Then we let it learn by playing, using **Proximal Policy Optimization (PPO)**. A checkpoint is a saved policy. In the figures, **imitation** has zero PPO games, and **PPO 4,096** means the policy has played 4,096 training games since imitation. That checkpoint won **89 of 100 fresh games against Chosen**.

## How much did playing improve the policy?

We reserved 50 setups at each of seven bot difficulties. A setup fixes the stage, fighters and game seed. Each policy plays it from both fighter slots, for 700 scored games per policy. A win earns one match point and a draw earns half. On the original held-out test, PPO 2,048 gained **300 points** over four-hour imitation (paired 95% interval +287.5 to +312). We later reopened the same bank for PPO 4,096 and compared its games with those archived results. [Original held-out comparison](docs/figures/final-test-20261130/review.json) · [Reopened bank results](docs/figures/reopened-bank/review.json)

| Policy | Wins / draws / losses | Points / 700 | Damage dealt / game | Damage taken / game | Net damage / game | Lives taken minus lost / game |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four-hour imitation | 361 / 14 / 325 | 368 | 296.6 | 339.6 | −43.0 | +0.03 |
| PPO · 2,048 games | 663 / 10 / 27 | 668 | 490.5 | 150.4 | +340.1 | +2.28 |
| **PPO · 4,096 games** | **677 / 11 / 12** | **682.5** | **453.7** | **118.6** | **+335.2** | **+2.39** |

The last doubling added **14.5 points** (95% interval +2.5 to +26.5). Against Chosen, the score went from 86 to 96 points out of 100. Across all seven levels, the policy both dealt and took less damage. Its mean net damage changed by −4.9 per game (−16.7 to +6.7). The intervals resample setups within each difficulty, keeping both slots and all compared policies together. They measure variation across matchups for this training run.

![Match points and net damage by difficulty for imitation, PPO-2,048 and PPO-4,096 on the same 700-game bank](docs/figures/reopened-bank/points-and-damage.png)

**Figure 2. Where did the extra wins come from?** Each row covers the same 100 games per policy against one bot difficulty. The left panel counts match points. The right shows net damage, the damage dealt minus the damage taken per game.

## Learning from demonstrations

The imitation policy learned to predict the demonstrator’s next buttons from 32,417 recorded games. Within each tick, attention lets the model relate individual fighters to nearby objects. We used the four-hour, width-256 model with all inputs as the starting point for PPO. [Policy implementation](brawl_lab/state_v6.py) · [Imitation learning curves](docs/figures/size-pilot-20261115/loss-vs-exposure.png)

| What we changed | What happened in games |
| --- | --- |
| Network width | Widths 256 and 512 won 174 and 173 of the same 350 games. At width 256 a decision took a median 6.3 ms on CPU, compared with 17.9 ms at width 512. [Width study](docs/figures/width-20261120/review.json) |
| History and objects | Shortening history from 64 to 32 ticks moved the pooled model from 36 to 36.5 points out of 70. Giving each fighter and object its own representation raised the observed score to 38.5. [History](docs/figures/history-20261124/review.json) · [Entity attention](docs/figures/entity-20261124/review.json) |
| Visible inputs | Hiding loose weapons reduced the score from 38.5 to 34. On the 56 matchups where both policies came within reach of a weapon, the mean pickup rate fell from 50.3% to 14.7%. Hiding opponent buttons gave 36.5 points. [Input study](docs/figures/inputs-20261125/review.json) · [Weapon encounters](docs/figures/inputs-20261125/weapon-encounters.csv) |
| Imitation time and weighting | Four, six and eight hours scored 38.5, 37 and 38 out of 70. Giving successful demonstrations more weight scored 37 at the same number of training updates and targets as ordinary four-hour imitation. [Training duration](docs/figures/imitation-20261125/review.json) · [Success weighting](docs/figures/success-weighted-20261126/review.json) |

An imitation policy can make a mistake and reach a position its teacher rarely visits. In an earlier experiment we tried DAgger, asking the teacher which buttons it would press in positions the learner reached. With corrected labels, that policy won 1 of 90 games against the three hardest bots. Its matched imitation control won 6. This experiment used an earlier policy and evaluator. [DAgger experiments](docs/history/training-history.tex)

## Learning across PPO checkpoints

The policy played Medium, Hard, Extreme and Chosen bots. It earned one reward point for taking a life and lost one for losing a life, with an extra penalty for a low-damage death. Dealing or receiving 100 damage added or subtracted one point. After every eight training games, PPO used the recorded decisions to update the weights. The full 4,096 games supplied 512 rounds of data and 23,531 optimizer steps. We froze the weights for each scored evaluation. [PPO implementation](brawl_lab/ppo_pilot.py) · [Training returns](docs/figures/ppo-20261128/training-returns.csv)

On the 70 development games, imitation scored 38.5. After 32, 128, 256, 512, 1,024 and 2,048 PPO games the scores were 38, 40.5, 45, 50, 60 and 67. At 128 games, mean net damage had already improved by 44.1 per game (+13.6 to +75.2), while the match-point interval still included zero. PPO 4,096 played the 700-game bank and the fresh Chosen set. [Checkpoint scores](docs/figures/ppo-20261128/review.json) · [Paired damage estimates](docs/figures/damage-by-stage/paired.csv)

![Development scores, training reward through 4,096 games, and scores on the three evaluation sets](docs/figures/ppo-20261128/learning-curve.png)

**Figure 3. Training reward and evaluation scores across checkpoints.** The dots show gains over imitation on the 70 development games, with paired 95% intervals. The line averages reward over the last 128 training games. In the grid, the first seven rows give the policy’s score against each bot across ten development games. The last two rows cover the fresh Chosen games and the reopened bank. A dash means the checkpoint did not play that set.

![Damage dealt per game against each bot on the 70-game development set and the 700-game bank through PPO-4,096](docs/figures/ppo-20261128/damage-by-bot.png)

**Figure 4. Damage dealt per game.** Read across a bot’s row within one panel to follow the same matchups through training. Both panels use the same damage scale. Total damage depends on how often attacks land and how long a fight lasts. [Net damage across all training stages](docs/figures/damage-by-stage/net-damage.png) · [Damage by checkpoint and opponent](docs/figures/damage-by-stage/summary.csv)

## What changed in the fights?

On 50 **fresh Chosen setups** played from both slots, PPO-2,048 went 84–2–14 (wins–draws–losses) and PPO-4,096 went 89–0–11. The win-rate gain was five percentage points (95% interval −5 to +15). The clearer change was in survival. The later policy took 83.2 less damage per game and improved net damage by **59.3** (+23.2 to +94.6). Of the 74 matchups both won, the later policy finished faster in 62. The median time saved across those 74 was 43 seconds. We stopped training against fixed bots here. The seven-level score was near its ceiling, while the Chosen games still showed a measurable gain in net damage. [Fresh Chosen games](docs/figures/chosen-followup-20261201/matches.csv) · [Paired estimates](docs/figures/chosen-followup-20261201/review.json)

Two Hard matchups show what those measures look like in individual games. We ranked the 100 Hard games in the seven-level bank by net damage gained from imitation to PPO-2,048 and took the middle two. Selection uses only those two older policies. The entries show the outcome and lives remaining at the end, policy first.

| Hard matchup | Imitation | PPO · 2,048 | PPO · 4,096 |
| --- | --- | --- | --- |
| Kor vs. Petra | Loss, 0–3 | Win, 2–0 in 148 s | Win, 3–0 in 102 s |
| Barraza vs. Val | Loss, 0–3 | Win, 2–0 in 313 s | Win, 2–0 in 206 s |

For a view of the earlier checkpoints, this short position replay follows Kor vs. Cross and Thea vs. Onyx on two development setups. At 512 games the policy lost the first life in both fights and won each with one life left. At 1,024 it won both with two lives left, and at 2,048 with all three. Gold tracks the policy and blue the bot. [Watch the matched exchanges](docs/figures/ppo-20261128/hard-exchanges.mp4)

In a separate 256-game self-play pilot, the policy starts at PPO 4,096 and trains against a frozen copy of that checkpoint. The tracker records the learner’s training returns and completed updates. [Self-play pilot](https://forge.coreweave.com/wandb/sagarck/brawl-lab/runs/sp256aud)

## Data and reproduction

The [original per-game scores](docs/figures/final-test-20261130/matches.csv) and the [4,096-game checkpoint’s scores](docs/figures/reopened-bank/ppo4096-matches.csv) join on `setup_id` and `policy_slot`. The [evaluation plan](experiments/ppo4096-followup-20261202/evaluation.json) pins the checkpoint, fixture bank and original scores by SHA-256. The [audit](experiments/ppo4096-followup-20261202/report_bank.py) checks the archived recordings and computes the paired intervals.

To rebuild the figures from the included data, run these commands with uv from the repository root.

```sh
uv run --no-project --with matplotlib --with numpy python docs/figures/game-state/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/reopened-bank/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/ppo-20261128/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/ppo-20261128/damage_by_bot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/damage-by-stage/build.py --plot
```

The repository includes the [policy and training code](brawl_lab/), [experiment schedules](experiments/) and [tests](tests/). Playing new matches requires the private game setup and model weights. The game assets and raw recordings are also kept separately.
