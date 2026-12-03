# Getting Brawlhalla game state

October 24, 2026, on this Mac, game 11.00 (Steam build, SWF `b4352ef2…`). Replays store setup, inputs and KOs; the game re-simulates them, so state has to come from the running game. Background research is summarized in [RESEARCH_PLAN.md](RESEARCH_PLAN.md#getting-game-state-researched-october-24-2026).

## Route 1: official replay viewer, tick by tick (no modification)

**Verified.** In a paused replay, one F6 press with a 40 ms hold and a 60 ms gap advances exactly one 16 ms simulation tick. The replay clock moved 10 seconds in exactly 625 presses in two separate runs (`runs/replay-step-003/ten-second-0{1,2}`). Every input timestamp in our local replay is a multiple of 16 ms, so a captured frame's tick gives its inputs directly. This replaces the earlier clock fit with 199–381 ms uncertainty.

Other verified viewer features in 11.00:

- **Replay Settings** (X): Show Full Names, Hitboxes, Hurtboxes, Damage, Force, Stun Time, Weapon Spawns.
- **Hide UI** (Z) removes the toolbar and keeps the stock and damage badges.
- **Camera mode** (V) with pan (arrows) and zoom (- and =). Zoomed out, the camera did not move a single pixel across 1,250 captured ticks, so screen positions map to world positions by one fixed transform.

`brawl_lab/tick_capture.py` anchors the tick from a clock change, hides the UI, then captures one frame per tick labelled with both players' held inputs. First run: 1,250 consecutive ticks (2815–4064) of Small Brawlhaven with hitbox and hurtbox overlays, in one session, at about 5 ticks per second of wall time (`runs/replay-step-003/tick-capture-01`).

**Correction found with Route 2's true state.** The viewer's clock runs about 31 ticks (0.5 s) ahead of simulation time. Frame motion matched true movement best with a −31-tick shift (correlation 0.53, versus 0.04 unshifted). The viewer also shows this match as 02:08 long, while the simulation ends at 125.8 s. `tick_capture.py` now applies the correction, and `ticks-corrected.jsonl` relabels the first capture. Whether the offset is the same for every replay is unverified.

**Positions from frames alone: not good enough yet.** With the fixed camera, screen and world coordinates are related by one scale (about 0.14 px per world unit at 640 px, equal on both axes). A crude foreground detector gave a held-out median error of about 310 world units. The match's x range is 5,492, so that's too coarse for a policy; a proper fighter detector is needed (`data/route1-tools/position_from_frames.py`). Damage, stocks, the current attack and stun can only be read off the badges and overlays, and no reader for them exists yet.

## Route 2: private state recorder (modified copy of the game)

**Verified on two replays.** A modified copy of the game (`data/game-mod/`, gitignored; details in `data/game-mod/NOTES.md`) writes the game's own entity state after every 16 ms step to `~/BrawlLabState/<ms>.jsonl`. It plays ordinary current-patch replay files. The installed game is untouched.

Checks on Small Brawlhaven (`runs/state-validate/smallbrawlhaven-001.json`). Eternity's End passed the same checks (`eternitysend-001.json`): 14,396 ticks, a 100% input match, and all five KOs on the exact tick, ending in Ulgrim's win as observed.

| Check | Result |
| --- | --- |
| Tick spacing | 7,893 ticks, every step exactly 16 ms |
| Inputs | A recorded field equals the replay's decoded input mask on 100% of ticks, both players, with no lag |
| KOs | The replay's three KO times (34,160; 86,800; 125,840 ms) are the exact ticks where Xull's life state changes |
| Outcome | Final stocks are Bodvar 3 and Xull 0, matching the observed result |
| Damage | Resets to 0 after each KO; KOs happened at 179–205 damage |

`brawl_lab/state_dataset.py` converts a log into `data/state/<match>.npz`. Per tick and player it stores x, y, velocity x and y, damage, life state, held input, the replay's input, and stocks, plus about 250 raw fields whose meanings are mostly unknown. It refuses a log whose length doesn't match the replay.

Field confidence: position and damage are verified. Velocity is likely: per-tick position change is 0.384 × velocity on both axes in the median. Unknown so far: facing, current attack and its frame, hitstun, jumps left, items.

**5× replay playback records every tick.** The replay viewer's maximum speed is 5×. Small Brawlhaven recorded at 5× had all 7,893 ticks and a 100% input match, and every x, y, velocity, damage, life-state, input and stock value was identical to the 1× recording. The match converted in about 25 seconds. Only 45 of the 252 raw fields were identical between the two runs, and 22 of those change during the match; the other 207 differ from run to run, so they are probably encoded or render-related. Keep only fields that are identical across runs when building training inputs.

### Running it

Quit the official game first; Steam must be running. The copy is launched inside a macOS sandbox that blocks all internet traffic and allows only local connections to the Steam client. Without the local exception, Steam's startup check fails.

```sh
sandbox-exec -p '(version 1)(allow default)(deny network-outbound (remote ip))(allow network-outbound (remote ip "localhost:*"))' \
  /bin/zsh data/game-mod/scripts/launch_recorder.sh
# In the copy: Replays, pick a match, play it to the end. Then:
uv run python -m brawl_lab.state_dataset ~/BrawlLabState/NEWEST.jsonl 'PATH/TO/match.replay' data/state/NEW.npz
```

### Rules and limits

Ubisoft's EULA prohibits decompiling and modifying the game; the user approved this private, offline experiment knowing that. Never distribute the copy, the patch or anything derived from the game's code, and never take the copy online. The patch also forces offline mode. The copy reported "Staying offline due to -forceoffline parameter" at startup. The patch is locked to this build, so each game update needs a rebuilt patch, and replays only play on the patch they were recorded on.

## Overnight bot-vs-bot collection (October 25, 2026)

A collector build of the private copy plays bot-vs-bot matches by itself: no keys, no clicks, no menus, fully offline in the sandbox. Bots think on every 16 ms step, and rendering and sound are skipped. Its input-change timing matched 1× play at Hard and Weak. `data/game-mod/scripts/overnight.py` supervised 6–8 copies from 02:00 to 11:30. It restarted stalled copies, backed off when swap passed 6 GB, and converted matches every 10 minutes.

| Result | Value |
| --- | --- |
| Collected | 499 sim-hours, 6,593 matches, in 9.5 hours (≈ 52× real time) |
| Converted (complete matches) | 6,553 matches, 497.4 h, 223.8 M player-ticks (`data/state/collector`, 5.6 GB) |
| Splits (whole matches) | train 451.5 h, val 22.9 h, test 23.0 h (`data/state/collector-manifest.json`) |
| Coverage | 70 legends; 13 "Small" 1v1 stages evenly; bot levels Weak–Chosen evenly (2,114–2,246 fighter-matches each) |
| Bot win rate by level | Weak 25%, Easy 29%, Medium 43%, Hard 73%, Extreme 72%, Chosen 80% |
| Match length | median 242 s (p10 136 s, p90 487 s) |
| Health | 2 stalled copies restarted; 42 partial matches skipped; swap 2.5–3.7 GB except one spike to 6 GB |

Each copy needs about 2.6 GB, so 8 copies is the most this 24 GB Mac sustains. Raw collector files take 6.9 GB in `~/BrawlLabState/collector`. Stats: `uv run python -m brawl_lab.state_stats data/state/collector`. For training at this size, `brawl_lab.state_pack` writes memory-mapped arrays and `state_policy --packed` reads windows from them.

## What the extra columns mean (October 25, 2026)

The collector logs 131 more columns than the policy uses, with obfuscated names. Lining them up with button presses, hits, landings and KOs over 99 training matches (`runs/analysis/field_events.py`, `field_check*.py`) gave these. The map lives in `brawl_lab/state_fields.py` and only holds for build `b4352ef2`.

| Meaning | Column | Evidence |
|---|---|---|
| Airborne | `B:_-Xs` | agrees with vertical motion on 97% of alive ticks |
| Air jumps used | `E:_-k4T` | 0 on the ground, +1 per jump press in the air |
| Stocks left | `E:_-J1z` | 3, 2, 1, drops at each KO |
| In a move | `B:_-k2m` | on at the Light/Heavy press, median 37 ticks (Light) or 48 (Heavy) |
| Which move | `C:_-a1H` | 166 distinct values after Light presses, 415 after Heavy |
| Last dodge press | `I:_-E2P` | game time of the press, every time |
| Dodge cooling down | `E:_-U5V` | nonzero for about 1.6 s after a dodge |
| Knocked back after a hit | `E:_-K1y` | 1 or 2 after every hit (0 on 81% of alive ticks, 0.2% of ticks just after a hit) |
| Hit taken at | `E:_-w3S` | game time of the last hit, updates on every hit |

Not found yet: facing direction and whether a weapon is held. `C:_-d6H` counts weapon pickups and throws instead. Those two are easier to read straight from the decompiled code than to guess from statistics. None of these columns are model inputs yet; the decision viewer shows them.

## Policy against the CPU, and real game frames (October 25, 2026)

A separate arena build of the private copy (`data/game-mod/NOTES.md`, Arena section) lets the trained policy play one fighter against a bot:

- **Lockstep:** each 16 ms step the game waits for the policy server (`brawl_lab.state_play`), so results don't depend on speed. The applied input matched the server's choice on 100% of ticks, and the server builds exactly the training features.
- **Speed:** 1.1–1.7× real time per copy, limited by the model on the CPU while training uses the GPU.
- **Fixed setups:** `brawl_lab.state_arena` gives every checkpoint the same seeds, stages and legends. Two runs with the same seed were identical on all 9,338 ticks.
- **Rendered frames:** `brawl_lab.state_render` replays both fighters' logged inputs and saves the real rendered frame after every step, plus an MP4 at exactly 62.5 fps, so video frame k is tick k. The re-simulated state matched the original on all 280 columns on the one match checked.

First smoke matches, with the step-10,000 checkpoint playing as Chosen against Weak:
1. **Loss, 0–3 in 63 s:** all three KOs were self-destructs. In the decision viewer the policy falls under the stage with both air jumps used and its dodge cooling down. At 52–58 s it flips between Dodge and no input on almost every tick (58 input changes per second; bots make 3–9), including while knocked out and right after respawning. That's the usual imitation-learning drift into states the bots never showed it.
2. **Win, 3–1.**

Viewer pages: `uv run python -m brawl_lab.state_viewer --arena runs/arena/RUN/matches/M.json --render runs/arena/render/NAME`.
