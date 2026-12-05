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

On that same bank, PPO won without losing a life in 422 games at 2,048 and 426 at 4,096. Games ending within one life fell from 125 to 90, and average game length fell from 164 to 141 seconds. [How the fights ended](analysis/results/replay-metrics/README.md) · [Results by stage](analysis/results/replay-metrics/bank-stages.png)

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

## Which sequences changed?

A Brawlhalla fight turns on short sequences: a hit that leads into the next, an attack on an opponent who has left the stage, a dodge followed by a counterattack, and the return after being knocked off. We defined each on the 70 development games, then counted it unchanged on the 700-game bank. [Definitions](experiments/interpretability-20261203/skills.py) · [Estimates and intervals](docs/figures/interpretability-20261203/review.json)

![Three film frames of a three-attack string, the eight most common two-attack strings per game for imitation and PPO 4,096, and three measures of strings and launches at each checkpoint](docs/figures/interpretability-20261203/strings.png)

**Figure 5. Strings of attacks.** The frames come from the game in Figure 1, where PPO 1,024 plays Petra and the Chosen bot plays Lin Fei. They show the first of that game’s four three-attack strings, each at an attack’s first hit. The dot plot counts ordered pairs of attacks within a string on the bank, for the eight pairs most common under PPO 4,096. The grids cover all seven difficulties, with the games per checkpoint in brackets. [Frame selection](docs/figures/interpretability-20261203/strips.json)

Brawlhalla names a Light attack by the direction held and by whether the fighter is in the air. A side light is thrown on the ground with Left or Right held, and a side air is the same input in the air. A **string** is a landed attack and the **follow-ups** that chain onto it. A follow-up’s first hit comes within 40 ticks (0.64 s) of the last hit of the landed attack before it, with no hit taken and no life lost in between.

The recording has no timer for how long a hit fighter stays unable to act. Strings are therefore defined by time alone, and the opponent could have escaped some follow-ups.

On the bank, 13.3% of imitation’s landed attacks were follow-ups and 25.7% of PPO 4,096’s (+12.4 points, 95% interval +11.5 to +13.3). Windows of 30 and 60 ticks give +12.1 and +12.6 points. Strings of three or more attacks went from 0.25 to 1.44 per game.

The learned strings start on the ground and finish in the air. PPO 4,096 follows 73% of its landed down lights and 50% of its landed side lights with another landed attack, against 22% and 25% for imitation, while under 1% of its landed side airs are followed. Side light into side air went from 0.10 to 2.01 per game. Neutral light into recovery, a Heavy attack in the air, went from 0.01 per game at PPO 2,048 to 0.45 at PPO 4,096.

The policy also keeps attacking once the opponent has left the stage. A fighter is **off the stage** while it is in the air with no fixed floor below it. An opponent off the stage took 3.4% of imitation’s landed attacks, 12.4% of PPO 2,048’s and 20.1% of PPO 4,096’s, which is 0.7, 4.1 and 6.1 attacks per game.

A **launch** is a life the opponent loses within 80 ticks (1.3 s) of an attack’s last hit. Launches make up 0.59 of the 1.76 lives imitation takes per game and 1.30 of PPO 4,096’s 2.88. The other lives ended later, four in five of them below the stage on the development games.

A follow-up delivered 13% of imitation’s launches and 35% of PPO 4,096’s (+22 points, +17 to +27). The opponent was already off the stage for 6% and 46% of them. Imitation’s most common launching attack was a signature, a Heavy on the ground (0.19 per game), and PPO 4,096’s was a side air (0.57 per game).

![Three film frames of a dodge followed by a landed attack, the probability of pressing Dodge around the start of an opponent attack for eight checkpoints, and four measures of dodging and returning to the stage at each checkpoint](docs/figures/interpretability-20261203/dodges.png)

**Figure 6. A dodge and its answer.** In the same game, Lin Fei starts a side light 454 units away, Petra is invulnerable as it arrives, and Petra’s neutral light lands 0.7 s after the attack began. Distances are in game units, and this stage’s floor is 1,870 units wide. The curves give the probability that the next input presses Dodge, tick by tick around the start of the 2,943 threats in 140 development games, with every checkpoint reading the same recorded inputs. Gray is imitation and blue is PPO 4,096, with 95% intervals as bands. The thin lines, darker with more training, are the six checkpoints between them.

A **threat** is an attack the opponent starts within 600 units while the policy’s fighter is free to act: alive and not in a move, a dodge or a hit reaction. A threat is **dodged** when the fighter is invulnerable from a dodge on at least one of its ticks. Imitation dodged 23% of threats, PPO 2,048 59% and PPO 4,096 46%, and the share of threats that hit went from 37.5% to 20.7% and 18.0%.

PPO 4,096 dodges less than PPO 2,048 and is still hit less (−2.7 points, −3.8 to −1.5). Of the threats it does not dodge, 24% hit, against 32% for PPO 2,048 and 45% for imitation. A dodged attack might have missed without the dodge, so these shares are not an estimate of what dodging prevents.

A dodge is **clean** when the threat misses, and **answered** when the fighter then lands an attack within 60 ticks (1 s) of the threat’s end. Imitation answered 18% of its clean dodges and PPO 4,096 73%. Part of the rise is a higher rate of landing attacks at any time. Windows of the same length started on every tick of the same games with both fighters alive hold a landed attack 16% and 40% of the time.

A threat that misses without a dodge is followed by a landed attack in 27% of cases for imitation and 65% for PPO 4,096. The trained policy punishes most missed attacks, dodged or not.

Those counts compare different games, because each checkpoint reaches its own positions. To compare decisions on the same inputs, we gave all eight checkpoints every tick of the 140 development games played by imitation and by PPO 2,048, each with its recorded 32 ticks of history. On 20 audited games, the rebuilt inputs equal those captured during play, and the recomputed probabilities agree with the logged ones to within 0.03 percentage points. [Audit](docs/figures/interpretability-20261203/audit.json)

On ticks where the recorded fighter is free with Dodge up, imitation gives Dodge 1.7% per tick in the eight ticks before a threat starts and 4.7% in its first twelve ticks, 2.8 times as much (2.5 to 3.1). PPO 4,096 gives 0.7% and 9.5%, 14.0 times as much (12.2 to 16.3). The contrast was largest at PPO 2,048, at 17.1 times.

The timing follows the distance. An attack that starts within 300 units draws every checkpoint’s peak two ticks later. For an attack that starts 300 to 600 units away, PPO 4,096 peaks six ticks after the start, at 11.7% (10.1 to 13.5) where imitation gives 2.7%.

Each tick averages the moments where the recorded fighter was still free, so later ticks cover fewer of them, 802 of 1,955 by tick 12 in the farther group. On 84 bank games, a third of them played by PPO 4,096, the first twelve ticks give 4.6% for imitation and 9.0% for PPO 4,096 (ratio 1.94, 1.78 to 2.13).

Returning to the stage changed least. A trip off the stage is one unbroken stretch off the stage, and the fighter is knocked off when a hit lands during the trip or in the 30 ticks before it. PPO 4,096 was knocked off 3.0 times per game against imitation’s 7.5, and went below the stage, lower than its lowest fixed floor, 1.6 times against 4.1.

Of the trips below the stage, 83% ended back on it for imitation, PPO 2,048 and PPO 4,096 alike (change from imitation −0.1 points, −3.5 to +2.7). The checkpoints in between returned less often on the development games: 60% of 43 trips at PPO 1,024 (−18 points from imitation, −32 to −7).

Lives lost below the stage fell with the number of trips, from 0.68 to 0.27 per game. Lives lost higher up, through the sides or the top, fell from 1.05 to 0.22.

Over all trips off the stage, PPO 4,096 made 7.1 per minute against 9.6 and lost the life on 2.7% of them against 4.6% (−1.8 points, −2.2 to −1.5). We corrected this measure twice after reading the bank. The first version misplaced moving platforms, and the second counted a grab as a lost life, because a grabbed fighter leaves the alive state for up to 21 ticks. The second correction lowered the share of trips lost by 0.8 to 1.0 points at each checkpoint and raised hits taken by 0.3 to 1.0 per minute.

## Where do attacks land?

The trained policy attacks when the opponent is close and leaves the ground less often. [Measures](experiments/interpretability-20261203/behavior.py)

![Opponent positions at the start of each attack for imitation and PPO 4,096, with the share of attacks that land and the time in the air at each checkpoint](docs/figures/interpretability-20261203/fights.png)

**Figure 7. Where attacks start and how often they land.** Each dot is one attack in the 100 bank games against Chosen. It marks where the opponent was when the attack started, relative to the policy’s fighter, which is drawn to scale and facing right. Positions are in game units. An attack lands when the opponent registers a hit before the move ends. The grids cover all seven difficulties, with the games per checkpoint in brackets.

Across the bank, 36.0% of imitation’s attacks landed and 64.2% of PPO 4,096’s, a gain of 28.1 points (95% interval +27.1 to +29.2). Attacks per minute rose from 17.7 to 21.6, and the share started within 300 units of the opponent rose from 34.2% to 48.6%.

Time in the air fell from 59.0% to 33.9% (−25.0 points, −26.8 to −23.2). Imitation was hit 29.6 times per minute in the air and 11.9 on the ground, or 22.3 overall, and PPO 4,096 was hit 13.0 times per minute. Imitation’s two rates at PPO 4,096’s time in the air would give 17.9, so the split between air and ground covers about half of the difference. Most of the rest is on the ground, where the rate fell to 6.0.

The last 2,048 games left the landing rate where it was (−0.3 points, −1.2 to +0.5). Time in the air rose by 6.2 points (+5.1 to +7.3), while hits per minute in the air fell from 32.0 to 26.6.

We also asked whether the policy got better at taking weapons. Unarmed and within 100 units of a weapon, PPO 2,048 picked it up on 45.5% of visits, no clear change from imitation’s 47.5% (−2.0, −6.1 to +2.1). PPO 4,096 picked it up on 58.7% (+11.2, +7.4 to +15.0).

## What does the policy respond to?

The same recorded inputs give each checkpoint’s probability for any button. At ticks where the fighter is free to act and a button is up, we read the probability that the next input presses it. On the ground within 300 units of the opponent, imitation presses attack (Light or Heavy) with probability 5.9% per tick and PPO 4,096 with 12.2%. Beyond 600 units the two give 0.45% and 0.19%.

In the air within 300 units, attack rises from 0.7% to 4.2%. It was still rising at the last checkpoint, from 3.1% at PPO 2,048.

Those positions differ in more than distance, so we edited that one input. We took moments where both fighters stand on the same floor, the policy’s fighter is free with Light, Heavy, Jump and Dodge up, and the floor has room for the opponent at every edited distance. That holds on 3.4% of the ticks its fighter is alive in these games.

Through the 32-tick history we slid the recorded opponent sideways so that it ends 100 to 800 units away, and left everything else as recorded. No game was played from an edited history. The curves describe the policy’s output and make no claim about how a fight would have continued.

![A game frame with rings at six distances from the policy’s fighter, beside the probability of pressing attack at each edited opponent distance for eight checkpoints, with no direction held and while holding toward the opponent](docs/figures/interpretability-20261203/decisions.png)

**Figure 8. The same moments with the opponent moved in the input.** The frame is from the game in Figure 1, where PPO 1,024 plays Petra and Lin Fei stands 1,263 units away. Rings mark the six distances the edit gives Lin Fei. The curves give the probability that the next input presses attack. The 2,310 moments come from 126 of the 140 games, at most one every two seconds. In 984 the fighter holds no sideways direction, and in 866 it holds the one toward the opponent. Gray is imitation and blue is PPO 4,096, with 95% intervals as bands. The thin lines, darker with more training, are the six checkpoints between them. [Edit](experiments/interpretability-20261203/edits.py) · [Drawn moment](docs/figures/interpretability-20261203/moment.json)

Over all moments, PPO 4,096 presses attack with probability 13.5% per tick when the opponent is placed 100 units away, against 6.5% for imitation (ratio 2.07, 95% interval 1.92 to 2.25). At 800 units both stay below 1%.

With no sideways direction held, imitation already attacks a near opponent, at 14.7% per tick at 100 units. That rose to 24.1% by 256 games, and PPO 4,096 gives 19.9% (18.3 to 21.8).

Holding toward the opponent, imitation gives 0.3% to 0.5% at every distance. The trained response came later. At 100 units it was 5.3% after 256 games and 11.9% after 1,024 and after 4,096 (10.3 to 13.5), and at 800 units PPO 4,096 gives 0.04%. In the remaining 460 moments the fighter holds away from the opponent, where PPO 4,096 gives 2.6% at 100 units.

On the ground, Light with a sideways direction held throws a side light, the opener of the most common string in Figure 5. On the bank, PPO 4,096 threw 4.5 side lights per minute against imitation’s 2.6 (+1.9, +1.6 to +2.2), and 73% of them landed against 45%. Its signatures fell from 1.6 to 0.2 per minute.

The averages hide a response that is close to all-or-nothing. At 100 units PPO 4,096 gives attack more than half of the probability in 13.4% of moments, and imitation in 6.0%. In the filmed moment with the largest response, the one we drew, PPO 4,096 gives attack 0.001% as recorded and 99.8% with Lin Fei at the nearest ring, where imitation gives 1.8%.

We froze the rule and ran it on 84 bank games, a third of them played by PPO 4,096. Attack at 100 units went from 7.8% to 14.7% (ratio 1.87, 1.68 to 2.11). It went from 0.7% to 11.4% (8.9 to 14.0) while holding toward the opponent, and from 17.2% to 21.8% with no direction held. On the games PPO 4,096 played itself, the two checkpoints give 4.6% and 13.8% over all moments.

One development result did not repeat. PPO 4,096’s attack probability at 800 units was 0.72 times imitation’s on the development games (0.60 to 0.82) and 0.94 times on the bank (0.72 to 1.11).

## Why does PPO sometimes struggle against Dummy?

PPO-4,096 won all 100 games against Easy and 88 against Dummy on the reopened bank. On ten development games shared with the built-in Chosen bot, PPO actually reached Dummy sooner in every opening. The difference appeared after respawn. Across their respective 100-game samples, PPO took 11 of 41 Dummy lives spent on high platforms. Chosen took 47 of 51. Near the floor both took every life.

![PPO movement during six windows of one game against Dummy, before and after Dummy respawned on a high platform](docs/figures/fight-paths/dummy-respawn.png)

**Figure 9. A win with 404 seconds of missed contact after respawn.** PPO hit Dummy on the floor and took its first life. After Dummy respawned above the gap on Small Grumpy Temple, PPO spent the remaining 404 seconds without landing another hit. Each panel traces six seconds. The orange diamond marks Dummy at the end of the window. [Matched opening paths, selection and per-life counts](docs/figures/fight-paths/README.md#getting-to-dummy)

![PPO sweeps Chosen from one slot and trades knockouts from the other](docs/figures/fight-paths/chosen-fights.png)

**Figure 10. The same two fighters played from opposite slots.** Each panel follows PPO (blue) and Chosen (gray) for the six seconds before PPO took a life. Below each fight, blue dots mark PPO's knockouts and gray dots mark Chosen's. [Game selection and recorded paths](docs/figures/fight-paths/README.md#a-sweep-and-a-last-stock-win)

## Data and reproduction

The [replay tables and paper figures](analysis/results/replay-metrics/README.md) cover the imitation variants, every evaluated PPO checkpoint through 4,096 and both self-play checkpoints. They include damage dealt and taken, stock margins, clean wins, close finishes, game length and recorded decision times. Each study has its own fixture counts.

The [original per-game scores](docs/figures/final-test-20261130/matches.csv) and the [4,096-game checkpoint’s scores](docs/figures/reopened-bank/ppo4096-matches.csv) join on `setup_id` and `policy_slot`. The [evaluation plan](experiments/ppo4096-followup-20261202/evaluation.json) pins the checkpoint, fixture bank and original scores by SHA-256. The [audit](experiments/ppo4096-followup-20261202/report_bank.py) checks the archived recordings and computes the paired intervals.

The sequence and decision study publishes its per-game counts of [sequences](docs/figures/interpretability-20261203/skills-bank.csv) and of [attacks, hits and trips](docs/figures/interpretability-20261203/fights-bank.csv), the [two-attack strings](docs/figures/interpretability-20261203/follow-ups-bank.csv), the [Dodge sums around each threat](docs/figures/interpretability-20261203/dodge-response.csv), the [edited-input sums](docs/figures/interpretability-20261203/edits.csv) and the [sums on the unedited recordings](docs/figures/interpretability-20261203/recorded.csv). Its [scripts](experiments/interpretability-20261203/common.py) read the private recordings and weights.

To rebuild the figures from the included data, run these commands with uv from the repository root.

```sh
uv run --no-project --with matplotlib --with numpy python docs/figures/game-state/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/reopened-bank/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/ppo-20261128/plot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/ppo-20261128/damage_by_bot.py
uv run --no-project --with matplotlib --with numpy python docs/figures/damage-by-stage/build.py --plot
uv run --no-project --with numpy python docs/figures/interpretability-20261203/review.py
uv run --no-project --with matplotlib --with numpy python docs/figures/interpretability-20261203/plot.py
```

The repository includes the [policy and training code](brawl_lab/), [experiment schedules](experiments/) and [tests](tests/). Playing new matches requires the private game setup and model weights. The game assets and raw recordings are also kept separately.
