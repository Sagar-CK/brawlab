# What a win can hide

PPO-4,096 won all 100 games against Easy on the reopened bank. Its weakest result came against Dummy, an opponent that never pressed a button. PPO won 88, drew 11 and lost one. The built-in Chosen bot won 99 and drew one on its 100 development games against Dummy. The two 100-game samples used different setups. All 11 PPO draws lasted the full eight minutes, nine with neither fighter losing a life. In the lone loss, PPO took zero damage, fell once and timed out one life behind. [All 100 PPO games](ppo-dummy-games.csv)

## Getting to Dummy

![Two matched approaches by Chosen and PPO](dummy-approaches.png)

On the ten development games both players played, PPO reached the first hit sooner and traveled a shorter distance in all ten. The median time from match start was 7.8 seconds for PPO and 10.3 for Chosen. Both won all ten, but PPO took 142 seconds per game on average and Chosen took 52. The open circle marks the start, the solid circle the fighter at first contact and the orange diamond the Dummy just before contact. Each row uses the same stage, fighters, seed and player slot. We ranked the ten paired differences in distance traveled before the first hit and drew the observed games nearest the 25th and 75th percentiles. Distances use the recorded movement of the fighter while in play.

![One game before and after Dummy respawned above the floor](dummy-respawn.png)

PPO won this eight-minute game on Small Grumpy Temple. After Dummy respawned, it went 404 seconds without hitting it. The six-second windows show the start, middle and end of each wait. The clocks in this figure start when Dummy becomes active on each life. Nine PPO games had an opening knockout near floor height followed by an untouched second life at least 400 game units above the floor. We chose the stage that occurred most often, then the lower median waiting time among its six games.

| Where Dummy stood | PPO lives hit | PPO lives taken | Chosen lives hit | Chosen lives taken |
| --- | ---: | ---: | ---: | ---: |
| Within 100 units of the floor | 196 / 196 | 196 / 196 | 204 / 204 | 204 / 204 |
| At least 400 units above the floor | 20 / 41 | 11 / 41 | 51 / 51 | 47 / 51 |

Height is the difference between the estimated floor on that stage and Dummy’s median resting height before the first hit or timeout. The table counts lives from the two 100-game samples. A game can contribute several lives, and respawn positions depend on earlier knockouts. These counts describe where each player struggled.

## A sweep and a last-stock win

![Six seconds before each of PPO's three knockouts from both slots of the same Chosen matchup](chosen-fights.png)

Blue follows PPO-4,096, gray follows Chosen. On Small Fangwild, PPO played Lord Vraxx from one slot and won without losing a life. With the fighters swapped it played Red Raptor, traded four knockouts, then took the deciding life. The timelines show the whole match. A dot above the line is a knockout for PPO and a dot below is a knockout for Chosen. A line stops while a fighter is out of play.

Of the 50 Chosen setups in the reopened bank, six gave PPO a 3–0 win in one slot and a 3–2 win in the other. We chose the lower median difference in duration among those six. The examples illustrate how two wins can unfold. The change in fighter and slot prevents attributing the difference to either alone.

## Rebuild

From the repository root, run the following command to draw all three figures from the included coordinates.

```sh
uv run --no-project --with matplotlib --with numpy python docs/figures/fight-paths/build.py
```

[Recorded coordinates](traces.json.gz) · [Game selection, timings and recording hashes](selection.json) · [Dummy lives](dummy-lives.csv) · [Plotting and selection code](build.py)

Adding `--extract` rebuilds the coordinates from the archived games under `runs/`. The shaded stage lines use recorded collision-surface coordinates. A stock score of 3–2 means the policy took three lives and lost two.
