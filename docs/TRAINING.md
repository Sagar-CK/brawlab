# Early replay and pixel training workflow

> Historical workflow from the early replay/pixel experiments. For the current structured-state action-policy study, start with the [roadmap](ROADMAP.md) and [size-pilot record](size-pilot-20261115.md). Status statements and launch commands below describe the earlier work.

The replay-data branch now runs locally and has trained four exploratory baselines on MPS. The current measured results, timing limitations, and reproducible commands are in [docs/LOCAL_RESULTS.md](LOCAL_RESULTS.md). Two independent bot matches provide provisional inputs and frames; no dataset has verified action timing or reward labels. Neither policy plays well, and the visual predictors do not beat the last-frame baseline.

`replay-audit`, `replay-decode`, `replay-export`, `replay-split`, `train-bc`, `train-replay-world`, and `replay-review` form the new offline workflow. Its 14-bit button representation is separate from the 12-action live PPO interface below. `--allow-provisional` is required for the current exploratory data. It does not promote the data to training-ready.

The following sections describe the existing live-control branch. Independent player routing, visual reward calibration, and resets remain unresolved. The user has authorized local testing and recording; there is no need to obtain that authorization again for this work.

## Components

- `Sources/BrawlMac`: persistent JSON-lines capture/control process. Joint actions share one bounded interval; timestamps still describe operating-system requests, not consumed simulation inputs.
- `brawl_lab/env.py`: PettingZoo-style two-agent interface and a single-player Gymnasium adapter. Observations are four stacked RGB frames plus player identity. There are 12 initial discrete actions.
- `brawl_lab/perception.py`: calibrated template recognition for stock counts and match/result screens; zero-sum stock rewards and terminal bonuses. Uncertain readings abort collection.
- `brawl_lab/collect.py`: frozen opponent sampling, alternating learner sides, bounded rollout chunks, fresh-policy identifiers, match summaries, and evaluation mode.
- `brawl_lab/models.py`: a CNN policy with a value head and a separate CNN/GRU visual predictor. The policy uses four-frame context; the world model has recurrent state.
- `brawl_lab/train.py`: PPO updates and supervised multi-step prediction of images, player-1 reward, and termination. PPO rejects stale or reused rollouts. World-model validation rejects shared recording sessions.
- `brawl_lab/planner.py`: fixed candidate and opponent-response sampling. Scores predicted rewards and final policy value. This is a baseline, not adaptive Agima or a trained planning strategy.
- `cloud/`: a Linux training image and command script. These do not run Brawlhalla.

## Before real self-play

These are unresolved prerequisites, not optional quality improvements:

1. Live testing and capture authorization (already given in this session).
2. Accepted synthetic controls and independent player routing on the Mac. The transport does not create separate keyboard/controller devices. If the game combines both key groups into one player, another backend is required.
3. A local Offline Play stock match with fixed arena, characters, weapons/settings, and capture dimensions. Infinite Training mode may not produce the stock/result events this reward scheme expects.
4. Calibrated, reviewed stock-count and result templates. Test separate saved examples for every label and reject ambiguous layouts. Capture at 512 pixels wide for HUD recognition; models receive 128x72 images.
5. A verified reset recipe from the result screen to a fresh match. Recipes use arrows, return, or space in bounded steps. Unknown screens stop the process. Time-limit truncation during a match currently stops collection and requires a manual restart.

The CLI defaults `controls_verified`, `two_player_routing_verified`, and `calibration_reviewed` to false. They record completed checks, not instructions to assume success. Changing them does not solve an input or perception problem.

## Offline preparation

From the project directory:

```sh
uv sync --python 3.12
uv run brawl-lab init-policy --config configs/mac.example.json --out checkpoints/policy-000.pt
uv run brawl-lab pool-add --config configs/mac.example.json --checkpoint checkpoints/policy-000.pt --pool checkpoints/pool.json
```

Initialization creates random weights, not a trained player. A random policy can generate diverse inputs, but effective combat may require substantial experience. The separate replay workflow supports imitation from decoded inputs. The live PPO trainer does not import replay masks or the original keyboard-recorder format directly.

Copy the example configuration to a new file and replace its bindings with the verified game bindings. All checkpoints bind to the observation/action/reward configuration. If those meanings change, initialize matching checkpoints rather than silently reusing incompatible weights.

## Calibration after capture is approved

Open `tools/calibrate.html` locally. Load already saved screenshots; the editor never captures the screen or sends images to a server. Select fixed rectangles for the match/result indicator and each player's stock count. Add labeled examples from multiple images, then download `calibration.json` beside your configuration.

The phase region needs `match`, `win_1`, and `win_2` examples, plus `draw` if relevant. Each stock region needs examples for all counts that occur. Keep rectangles fixed across examples and exclude animated backgrounds. Review held-out saved screenshots with:

```sh
uv run brawl-lab inspect-calibration --config configs/mac.json --image saved-frame.jpg
```

The defaults for template error and separation are starting values, not validated thresholds. Static matching may prove too fragile. If so, improve the detector before using its labels as rewards. Damage, exact positions, hitboxes, and animation state are not extracted.

An example reset recipe format is `[{"keys": ["return"], "ms": 100}]`. This is only the JSON shape, not a known Brawlhalla navigation sequence. Establish the actual sequence after approval. Successful reset requires consecutive fresh-match observations with the configured starting stocks.

## Collect one fresh PPO batch

Only after the prerequisites and explicit approval:

```sh
uv run brawl-lab collect --config configs/mac.json --checkpoint checkpoints/policy-000.pt --pool checkpoints/pool.json --out runs/batch-000 --steps 1024 --live-approved
```

The game must be in a fresh match. A countdown permits focusing it. The current native interface stops on focus loss or Escape; collection occupies the Mac. Both policies run locally, and weights stay fixed throughout the collection run. The learner changes sides between matches. Opponents are sampled uniformly from frozen pool entries.

Each chunk saves a deduplicated sequence of images, joint actions, log probabilities, value estimates, observed rewards, endings, elapsed times, and checkpoint identities. A complete batch can include partial final matches, which bootstrap from the policy's next value. No dummy reward is inserted when perception fails.

Data are issued controls, with user verification that the game accepts the interface. They are not engine-confirmed input events. The template detector is not an internal game-state oracle.

## Update the policy

```sh
uv run brawl-lab train-ppo --config configs/mac.json --checkpoint checkpoints/policy-000.pt --data runs/batch-000/rollouts --out checkpoints/policy-001.pt --device cpu
uv run brawl-lab pool-add --config configs/mac.json --checkpoint checkpoints/policy-001.pt --pool checkpoints/pool.json
```

On a suitable GPU host use `--device cuda`. The implementation uses clipped PPO, a value loss, entropy regularization, gradient clipping, and a KL stopping threshold. Discounting accounts for measured elapsed time relative to the configured action interval. This prototype uses a new optimizer for each batch update. Its hyperparameters need empirical validation.

The next PPO batch must be collected with `policy-001.pt`. Old batches can remain useful for world modeling; they cannot be repeatedly passed into ordinary on-policy PPO. A checkpoint records consumed data hashes and its parent checkpoint.

## Train the predictor

Collect separate sessions for training and validation, with each entire session assigned to one split. Put their rollout files into `data/train` and `data/valid`.

```sh
uv run brawl-lab train-world --config configs/mac.json --train-data data/train --valid-data data/valid --out checkpoints/world-001.pt --horizon 3 --epochs 5 --device cuda
```

The model conditions on both issued actions and elapsed time. During training it feeds its predicted images forward for several steps and compares them with real subsequent frames. It also predicts observed rewards and termination. It does not receive future real frames as its recurrent context. The trainer checks that recording sessions and identical files do not overlap between splits.

The current loss is a starter objective, not a complete scientific evaluation. Before claiming a useful model, compare held-out visual/event accuracy with persistence and an independently trained action-free baseline. Rare terminal outcomes need enough examples; a low average loss alone does not establish reliable planning.

## Evaluate direct actions versus lookahead

Build a separate evaluation pool of frozen checkpoints not used to select the final method. Run equal conditions and record match outcomes and latency:

```sh
uv run brawl-lab evaluate --config configs/mac.json --checkpoint checkpoints/policy-001.pt --pool checkpoints/evaluation-pool.json --out runs/eval-direct --steps 1024 --live-approved
uv run brawl-lab evaluate --config configs/mac.json --checkpoint checkpoints/policy-001.pt --pool checkpoints/evaluation-pool.json --world-checkpoint checkpoints/world-001.pt --out runs/eval-lookahead --steps 1024 --live-approved
```

Each command is a separate live session requiring approval. A collection step limit can end mid-match; only completed matches enter win/loss counts. The initial lookahead uses up to four candidate moves, three sampled opponent responses, and three imagined steps. It uses the learner as an approximate opponent model, not the held-out opponent's actual future actions or weights. This approximate response model is a hypothesis to test.

Lookahead evaluation actions have no PPO behavior probability and cannot be used as ordinary PPO training samples. The game advances during model inference. If timing exceeds the configured limit, collection stops. A persistent transport reduces startup overhead but does not freeze physics.

## Cloud handoff

Prepare a local archive after real rollouts exist:

```sh
uv run brawl-lab bundle --config configs/mac.json --checkpoint checkpoints/policy-000.pt --train-data data/train --valid-data data/valid --out training-bundle.tar.gz
```

The archive includes package sources, pinned dependencies, the chosen checkpoint, selected rollouts, configuration, and a checksum manifest. It does not upload anything or include local credentials, the native game binary, or unrelated files.

Transfer the archive to an approved CUDA GPU resource, extract it, enter `project`, and run `sh cloud/train.sh ppo` or `sh cloud/train.sh world`. For PPO, the train split must contain only fresh data from the bundled policy. For world modeling, the train and validation split requirements above apply. Stop the paid resource after the job and retrieve checkpoints plus metrics.

The Dockerfile is an alternative packaging path using the same code and lockfile. Cloud execution and CUDA compatibility have not been tested. Start with a small bounded job and measure memory, runtime, and cost before expanding. No budget is spent by preparing the bundle.

## Verification and remaining work

Offline tests use explicitly labeled synthetic image fixtures and never connect to a game. They verify approval gates, bindings, zero-sum rewards, uncertain templates, joint action/termination handling, time-limit bootstrapping, policy-version checks, an actual tiny PPO parameter update, a tiny recurrent-model update, and split-leakage rejection. These results are software checks, not evidence of agent skill.

October 23 smoke testing confirmed all three macOS permissions and real game-window capture after fixing AppKit initialization. Twelve 512-pixel menu captures averaged 77.9 ms in the capture API; separate-process wall time averaged 200.6 ms. This is not gameplay control throughput. The native adapter now supports opt-in startup activation (`--activate true`), and still stops on focus loss. Evidence and current limitations are recorded in `runs/local-smoke-2026-10-23/report.json`.

The subsequent Training smoke test visibly verified native movement, jumping, and a light attack. WASD and arrow keys both moved Bodvar while the Sentinel dummy remained still, so the current configuration does not supply independent fighter control. A two-second recording achieved 20 frames at 9.97 FPS with no missed frame deadlines, but the maximum keyboard polling gap was 83.8 ms. Action durations also overran their requested intervals in some samples; this is not exact stepping or a long-duration reliability result.

Still pending: independent Mac input routing, HUD calibration, reset calibration, long-duration persistent gameplay throughput, a held-out gameplay evaluation, and an actual cloud training run. Keyboard A and Keyboard B labels alone do not prove independent fighter routing. Replay F5/F6 requests are implemented, but exact consumed simulation stepping and accelerated simulation remain unverified. See the measured replay tests in docs/LOCAL_RESULTS.md.
