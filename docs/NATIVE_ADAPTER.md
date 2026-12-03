# Brawl Lab for macOS

A native interface to the actual Brawlhalla game: capture its window, record selected keyboard controls, and request short actions from Python. This is the first piece of an Agima-inspired project about choosing actions by predicting their consequences.

**Status:** the Swift executable builds on this Apple Silicon Mac. The package includes a persistent native transport, a two-agent environment interface, visual outcome detection requiring calibration, an opponent pool, self-play rollout collection, a CNN policy with PPO training, a recurrent world model, a visual lookahead evaluator, and a cloud training bundle command. A two-minute real bot-fight video pilot has been collected; it is not action-labelled or ready for the current trainers. Exploratory replay models have since trained on MPS; see [LOCAL_RESULTS.md](LOCAL_RESULTS.md) for their poor baseline results and provisional timing. See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the combined human-data and imagination plan.

**Live smoke testing was approved and run on October 23, 2026.** Brawlhalla is installed and running. Screen Recording, Accessibility, and Input Monitoring pass. Window capture now works after initializing AppKit in the native executable. Native movement, jumping, and a light attack were visibly accepted in Training on Small Brawlhaven. A two-second recording produced 20 frames at 9.97 FPS. Both keyboard groups moved the same fighter; independent player routing, rewards, and reset remain unverified. Live self-play remains untrained; later offline replay experiments are documented separately. Evidence and limitations are saved in `runs/local-smoke-2026-10-23/report.json`.

**Mac self-play is not yet operational.** Independent two-player routing is unresolved: the native transport sends two logical key groups to one process, which does not create two physical keyboard or controller identities. It will only control separate fighters if the game supports and is configured for that mapping. Brawlhalla's original multi-keyboard announcement specified Windows. The training CLI refuses collection until independent routing, control acceptance, and visual calibration are verified. A different device or engine backend may be necessary; do not toggle verification fields merely to bypass this limitation.

Read [TRAINING.md](TRAINING.md) for the new training workflow and [BRAWLGYM_COMPARISON.md](BRAWLGYM_COMPARISON.md) for exactly what the upstream project provides. The instructions below cover the lower-level recorder, which is useful even before self-play works.

## Setup

1. Install [Steam](https://store.steampowered.com/about/) and [Brawlhalla](https://store.steampowered.com/app/291550/Brawlhalla/). Steam lists a Mac version. Start a local Training session in windowed mode.
2. Open Terminal and run:

   ```sh
   cd brawlab
   ./bin/brawl-mac doctor
   ./bin/brawl-mac permissions
   ```

3. In **System Settings > Privacy & Security**, enable the requested permissions for the application macOS identifies as responsible, usually Terminal when running these commands there. Screen Recording enables game images, Input Monitoring enables the configured game controls, and Accessibility enables synthetic controls. macOS requires you to approve these switches. Restart the invoking application if requested, then run `doctor` again.
4. Check that the game window is discoverable:

   ```sh
   ./bin/brawl-mac windows
   ./bin/brawl-mac observe --out first-frame.jpg --width 256
   ```

If more than one window is listed, add `--window-id ID` to capture and control commands. Existing captures and session directories are never overwritten. Use a new filename for each attempt.

## First recording

Confirm the actual keyboard bindings in Brawlhalla. The recorder's default key list is only a list to monitor; it does not configure the game's controls. Keyboard layouts use physical US key positions.

Run the following, then switch to the game during the five-second countdown and play for 30 seconds:

```sh
./bin/brawl-mac record --out data/pilot-001 --seconds 30 --fps 10 --width 256 --countdown 5 --keys a,s,d,w,j,k,l,space,up,down,left,right,z,x,c
python3 python/session_data.py data/pilot-001 --export data/pilot-001/transitions.jsonl
```

Escape, switching to another app, or interrupting the process stops recording. A partial session and a summary are retained if recording has already started. Recording stops rather than collecting controls from other apps. The Escape key may also open the game's menu.

Each session contains:

- `manifest.json`: game/window identity, capture settings, selected keys, and data provenance.
- `frames/*.jpg`: images of the selected game window.
- `events.jsonl`: capture request/completion times and changes in polled key states.
- `summary.json`: achieved frame rate, missed deadlines, maximum keyboard polling gap, and stop reason.
- `transitions.jsonl`, after export: consecutive images, estimated elapsed time, and the key combinations held between them.

Keep a small `notes.json` beside each recording with the arena, characters, weapons, key-to-player mapping, opponent type, game settings, and whether the session contains menus or resets. Do not mix sessions with different settings without labeling them. A controller's inputs and a bot's inputs are not recorded by the keyboard sampler.

## Verify control separately

In a local Training session, configure `d` as right movement, release the keyboard, and run:

```sh
./bin/brawl-mac act --keys d --ms 100 --countdown 5
```

Switch to the game during the countdown. Verify that the character moves right. The executable only targets the selected Brawlhalla process and releases requested keys when the action ends or the game loses focus. A successful JSON response means events were requested; it does not prove that the game consumed them. If movement does not occur, stop here and investigate event delivery before collecting scripted training data.

`record`, `act`, and `serve` also accept `--activate true` to bring the selected Brawlhalla application forward once at startup. The default leaves focus to the user. Activation does not disable the focus guard or reacquire focus after a switch: clicking T3, Arc, or another app still stops the operation. Screenshot-only `observe` can run while the game is in the background.

The game's Controls screen on this Mac lists Keyboard A (arrows, `c` quick attack, `x` heavy attack, `z` dodge) and Keyboard B (WASD, `j` quick attack, `k` heavy attack, `l` dodge). These are observed binding schemes, not proof of two independent players. The example's Keyboard A quick-attack/dodge mapping was corrected after inspecting that screen; verification flags remain false.

## Python integration

The subprocess bridge is intended for an initial prototype. It incurs process and screenshot overhead on every step; measure it before choosing a control frequency.

```python
import sys
sys.path.insert(0, "python")
from mac_brawl import MacBrawl

env = MacBrawl(window_id=YOUR_WINDOW_ID, output="data/policy-pilot")
# Run from a script while the game is foreground.
transition = env.step(["d"], milliseconds=100)
```

This original `python/mac_brawl.py` bridge returns the before image, requested input, after image, and timing metadata. `reward`, `terminated`, and the opponent's action are `None`. Its `reset()` raises `NotImplementedError`. The newer `brawl_lab` package implements these higher-level interfaces using calibrated visual outcomes and result-screen reset recipes; see TRAINING.md for their prerequisites and limits.

## Timing and environment limitations

This uses the existing Brawlhalla game. It does not recreate its physics or port Brawlgym's Windows internals.

- The game runs continuously during observation, model inference, and action delivery. There is no exact frame stepping, accelerated simulation, or arbitrary state restoration.
- Capture request and completion times measure API calls. Their midpoints estimate image times; they are not game-engine timestamps or guaranteed bounds on when pixels were rendered.
- Keyboard states are sampled at a target 200 Hz. Very short presses may be missed, and macOS scheduling can introduce longer gaps. Inputs recorded here are not proof of what the game consumed.
- The recorder itself does not identify rewards or resets. The newer training package has stock-count rewards and result detection through calibrated templates, plus result-screen reset recipes. These require real calibration and validation. Damage, hit events, exact positions, and engine-state restoration remain unavailable.
- Start with fixed resolution, arena, characters, and weapons. Resizing during a recording can change the captured image geometry.
- This collector is for local Training and Offline Play. Self-play is a later experiment, after two-player control and evaluation are working.

## Build and checks

The native recorder requires macOS 14 or newer and Apple command-line developer tools. Its original data validator uses Python 3.10 or newer without extra dependencies. The training package uses Python 3.11 through 3.13 and the dependencies pinned in uv.lock.

```sh
bash build.sh
swift run BrawlCoreChecks
python3 -m unittest discover -s python -p 'test_*.py' -v
uv sync --python 3.12
uv run pytest -q
```

The Swift checks cover allowed controls, numeric bounds, CLI ambiguity, and application matching. Python tests cover variable-duration action alignment, frame path validation, and missing initial input state. These checks do not replace a live gameplay test.

See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the proposed experiment and its completion criteria.

## Replay controls and offline OCR

`serve-replay` is a separate persistent transport accepting only `observe` and `replay_step` (F5/F6). It rejects gameplay steps and menu commands. See `brawl_lab/replay_capture.py`. Requests are guarded by focus and Escape, and responses explicitly do not confirm consumed simulation frames. Live tests did not establish exact stepping.

`bash build.sh` also produces `bin/brawl-ocr`. Run it after recording finishes: `bin/brawl-ocr EVENTS.jsonl NEW_OCR.jsonl`. It uses Apple's Vision framework on saved images and does not need game access. The clock fit, replay identity checks, and uncertainty handling are described in [LOCAL_RESULTS.md](LOCAL_RESULTS.md).
