> Archived November 16, 2026. For the current action-policy study, see [the roadmap](../ROADMAP.md) and [research protocol](../RESEARCH_PLAN.md).

# Brawlhalla: human demonstrations plus learned imagination

Experiment protocol updated November 9, 2026; the dated implementation history below is retained. The user's two explicit inspirations are [Agima](https://x.com/jiaxin_ge_/status/2113679041178005613) for imagination and [Eric Gu's HAL](https://x.com/ericyuegu/status/2111135329558180041) for the training pipeline. Human-data pretraining does not replace our learned world model or policy research.

The central experiment is whether learned imagination improves decisions against a reacting opponent under a measured latency budget. Compare a policy acting directly, policy plus world-model lookahead, and later a policy improved using imagined rollouts. Use the same held-out matchups and clearly account for extra training and inference compute.

## Controlled ablations, November 9

Compare ideas under equivalent parameter, compute, real-data and closed-loop evaluation budgets. Change one factor at a time before combining improvements. An ablation is a test with and without a particular ingredient. The primary outcome is performance when the policy controls a fighter in actual Brawlhalla. Prediction loss and the appearance of generated gameplay help diagnose results; neither establishes transfer.

This protocol defines the comparisons. Run sizes and spending are not yet selected, and the existing trainer does not enforce all of these controls.

### What stays equal

| Resource | Control |
| --- | --- |
| Parameters | Match total learned capacity across the system, initially within 1%, using useful capacity rather than unused weights. Count the encoder, policy, critic, world model, reward/termination heads, opponent model and image decoder, counting shared weights once. Report trainable, frozen and deployed counts separately. Match policy capacity exactly for an imagination-on/off mechanism test; use a separate total-capacity comparison when allocating parameters between policy and world model changes. |
| Training compute | Compare at fixed cumulative training FLOPs, meaning arithmetic operations, initially within 5%. Profile forward passes, backward passes, imagined trajectory generation and all auxiliary training. Use the same accelerator, precision and implementation settings. Record device-hours, preprocessing, startup, validation, peak memory and cost separately. Equal updates, parameters or GPU rental time alone do not establish equal arithmetic work. |
| Real data | Freeze exact match hashes, game builds, splits, mixture weights, fighter perspectives, preprocessing and available labels. Both players' controls and the action timing must agree. Split whole matches; group duplicate setups and, for human generalization tests, player identities. Every arm gets the same real dataset. Count real examples processed, context ticks, supervised targets and generated transitions separately. |
| Tuning | Give every arm the same number of candidate configurations, training seeds, development evaluations and tuning-compute allowance. Freeze reward, optimizer family, sampling settings and checkpoint-selection rule unless they are the named factor. Account for pretraining in every arm that uses it, including a common starting checkpoint. |
| Deployment | Use the same observation availability, action vocabulary, decision cadence, action hold duration, game build and hardware. Impose a common end-to-end decision deadline and inference-compute ceiling; report actual usage. Charge planning for every candidate, opponent response and model step. A slower arm cannot receive extra game time to decide. |

Equal real data means the same source matches, not necessarily the same number of training passes. If one architecture costs more per example, equal compute gives it fewer passes. Show a separate equal-exposure comparison using identical indexed batches to distinguish optimization speed from performance under a compute budget. Do not describe that second comparison as compute matched. No padding computation is useful evidence.

For context-length tests, score the same target timestamps with sufficient preceding history in both loaders. Change only which history the model can access. Specify the actual attention mask and total receptive field: a 256-tick window in every layer and a 256-tick total history are different experiments. Width or capacity adjustments used to match resources must be recorded as part of the comparison.

### Policy ingredients

Choose one common policy reference and retrain its controls on the frozen data. Historical checkpoints remain practical references, since differences in training history prevent treating them as isolated ablations.

| Factor | Paired test | Data preparation |
| --- | --- | --- |
| Return conditioning | Requested-return input on/off; preserve the rest of the recipe. Select the requested return using development data only, never future evaluation outcomes. | Derive rewards and return labels from existing state recordings. Freeze the reward definition and return horizon. |
| Nonlinear action head | Linear versus MLP head with independent future-action outputs. | Existing controller labels; no collection. Reallocate useful capacity to match total parameters. |
| Autoregressive action chunk | Independent versus sequential predictions of actions within the chunk, using the same MLP head family. Hold chunk length and execution cadence fixed. | Repack the same future input masks. Verify training-time teacher forcing and live sampling paths. |
| History | Shorter versus longer access to past observations with a stated attention mask. | Recut existing matches around the same scored targets; no collection. Count additional context processing. |
| Stage geometry | Stage ID alone versus explicit geometry. | Existing stage tables and recorded platform positions can be joined; derive motion from consecutive ticks. Check the table's game-build hash. |
| Legend attributes | Legend ID alone versus explicit stats and weapon information. | Join verified game tables to existing recordings. Missing attributes require table extraction and validation; unrecorded changing properties require new logging. |

Test these separately before choosing a combination. For a claimed interaction, run all four combinations of the two factors; sequentially adding features does not isolate an interaction. Entity attention versus pooling is another separate encoding test, reusing the existing matched v6 inputs rather than changing observations and history at the same time.

### Does dreaming improve the policy?

Run the following within a fixed observation family: first structured state if testing reuse of existing data, or aligned images if testing visual dreams. A state policy versus a pixel policy changes the observation problem as well as the architecture and is a separate comparison. A visual-only model versus one with state supervision is also a named factor.

| Arm | Training and action selection | Purpose |
| --- | --- | --- |
| Direct policy | Learn from the frozen real data and act directly. Spend its full parameter and compute allowance on useful policy training. | Resource-matched baseline. |
| Policy with predictive training | Learn action-dependent dynamics as an auxiliary objective alongside the policy, without imagined policy updates or live planning. | Test whether predictive training itself helps. |
| Policy trained in dreams | Use the same predictive architecture and train the policy on short imagined trajectories rooted in real training states. Reallocate the fixed compute allowance from real-data updates to imagination. Act directly in the game. | Test the value of imagined experience. |
| Policy with live planning | Use the same trained checkpoint as the preceding arm, with planning on/off at evaluation. | Isolate action selection through lookahead. This shares training compute exactly but consumes different inference compute; report it under the common deployment ceiling. |

For the second and third arms, keep policy/world-model capacity and initialization paired. The no-imagination arm uses its saved compute for valid real-data objectives, not PPO on stale replay actions. Also compare the full dreaming system with the direct-policy arm at equal total system capacity. These answer different questions: whether imagination helps a fixed system, and whether spending the available resources on that system beats spending them on a policy.

The opponent model must choose fresh actions after each imagined observation. It cannot follow the original match's future inputs after our policy changes the trajectory. Rewards, termination and state transitions must be learned or derived from the imagined state, with no access to future real observations. Check action response, hit/miss, damage, cooldowns, recovery and KOs across increasing horizons before using a horizon for policy training.

Existing state/action sequences support transition targets, reward labels and imagined starting states; deriving these needs conversion and alignment checks. Visual arms require synchronized frames, obtained by rendering compatible recorded matches with verified timing or collecting new paired recordings. Missing combat state and recorder overflow require new logging and collection where reconstruction is impossible. Give every arm in a comparison the same resulting dataset, rather than adding new recordings to only the newest model.

Keep public human data as its own factor: compare bot-only and human-mixed datasets with equal unique real ticks and training budgets, replacing a fixed share rather than adding extra hours. Run the selected policy/dreaming comparison on both mixes to measure whether human data changes the benefit of imagination. Native replay inputs need compatible reconstruction; unlabelled video needs a separately evaluated action-inference pipeline, whose training and data costs must be counted.

Start with frozen real data to make data identity enforceable. A later online comparison can match real environment steps, opponent schedules and compute, but policies will visit different states. Label that as equal collection budget, not identical trajectories. Do not pool another policy's trajectories into ordinary on-policy PPO.

### Closed-loop evaluation and uncertainty

Freeze a clean development bank and a sealed final bank. The existing 270-setup schedules and arena runner provide a starting point, but audit overlap against every training source and starting checkpoint. The RL design documents historical reuse of development setups in training; those results are useful references but do not establish held-out generalization. Replace contaminated banks for new experiments. Reuse the reserved final bank only after verifying that it remains unexposed.

Pair every arm on identical game seeds, opponent levels, legends, stages and sampling settings. Include mirrored fighter slots for each setup, and hold those pairs together in analysis. Start with the existing Hard, Extreme and Chosen opponents; use a separately frozen set of opponent policies when testing broader opponent generalization. The trained agent observes and acts throughout the real match. There are no teacher corrections during evaluation.

Use win rate averaged equally across the three bot levels as the primary metric, with draws worth half and the match-limit rule fixed beforehand. Report each opponent level, net stocks, damage margin, recovery failures, the existing low-damage-KO proxy for self-destructs, and end-to-end latency. Keep model timeouts and invalid actions in the result under a common declared forfeit rule. Retry infrastructure failures under a fixed limit and retain their logs; an incomplete bank cannot become a favorable subset. Randomize or interleave arm order to reduce machine-load effects.

Use at least three independently trained seeds for a confirmation comparison, increasing that count if uncertainty remains too large. Pair initialization and data-order seeds where architectures permit. Report every seed and paired confidence intervals that account for both training seeds and game setups; games from one trained checkpoint are not independent training runs. With few seeds, intervals remain uncertain. This follows the motivation in [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264).

Set the smallest useful improvement, number of runs and comparison family before final evaluation. Use development results for tuning; freeze finalists and their checkpoints before opening the final bank. Adjust for multiple comparisons if claiming several independent improvements. Do not keep adding final-bank games until a preferred result appears. If the interval spans both a useful gain and a useful loss, report the result as inconclusive.

Plot real-game performance against cumulative training compute, with uncertainty, at common predeclared checkpoints. Accompany it with parameter counts, unique real data, data exposures, generated transitions, inference latency and actual cost. Record prediction diagnostics separately from the primary gameplay result.

### Implementation order

1. Freeze the comparison manifest: factors, data hashes, observation contract, total component counts, compute and tuning limits, seeds, evaluation schedules, metrics and stopping rules. Choose numeric run budgets from a short cost profile before scheduling training.
2. Extend the indexed trainer with cumulative compute accounting across all stages and resumes. Existing v6 batching and source fingerprints are reusable; equal-compute stopping is new. The earlier v6 pair matched parameters and target exposure, not total compute.
3. Extend arena validation to enforce the complete paired schedule, mirrored slots, model/build hashes, deadline behavior and failure accounting. The existing comparison script accepts intersections of completed games and reports standard errors; it needs stricter completeness checks and uncertainty across training seeds.
4. Run a small correctness/cost pilot for the selected pair, then the matched training and development evaluations. Start additional factors only within the declared experiment budget. Reserve confirmation seeds and final evaluation in that budget rather than spending everything on exploration.

## Historical implementation, October 23

The later local implementation supersedes the historical collection status below. We have 539 unique raw replays, 538 decoded replays with 2,425,405 input events, two independently recorded bot matches, and 6,337 provisional visual frames. Four small models were trained on the Mac GPU and evaluated across whole-match splits. Neither the policy nor the world model passes its simple baseline comparison. Action timing, rewards, resets, and independent controls remain open. See [docs/LOCAL_RESULTS.md](../LOCAL_RESULTS.md) for evidence, commands, and limitations.

## Directions to explore (noted October 24, 2026)

The user wants to try both of these. Neither has started.

1. **State-only policy, HAL-style.** Predict the next controller inputs from a sliding window of the last N frames of structured game state plus past controller inputs. No images or pixels. Train by behavior cloning; this trains only the policy. HAL's reference point: a 256-frame window, outputting a chunk of future controller inputs. HAL also tried a head that predicted next-frame game state from the shared trunk and dropped it as "strictly worse than devoting all parameters to policy alone" ([Part 2](https://ericyuegu.com/hillclimbing-melee)).
   - **Gate:** Brawlhalla replay files store inputs, not state. Our decoder does not reconstruct positions, velocity, damage, hitboxes, or physics ([docs/LOCAL_RESULTS.md](../LOCAL_RESULTS.md)). Structured state has to come from elsewhere: Brawlgym's numerical observations (positions, velocities, fighter conditions, stage probes), whose native backend is Windows-specific ([BRAWLGYM_COMPARISON.md](../BRAWLGYM_COMPARISON.md)), or state extracted from rendered replays.
2. **Policy plus world model, Agima-style.** Keep a policy like (1) and add a world model that predicts what follows an action, then use it to imagine before acting. How Agima splits the roles ([paper](https://arxiv.org/html/2610.26845v1)): one BAGEL-based model observes real game images; the text it generates proposes actions (policy) and the images it generates predict the next frames (world model). So its policy does read pixels; only its world model outputs them. It was not trained policy first: Agima-A7B was fine-tuned from BAGEL in one SFT stage, jointly on action tokens (cross-entropy) and next-frame images (MSE). The action-only "No Imagine" baseline is a separate fine-tune from the same backbone. GRPO then updated only the text tokens, so RL improved the policy, not the world model.
   - **Open choices:** predict the next structured state (same space as the policy) or the next frame (pixels, as in Agima); separate network or shared trunk. Given HAL's dropped state head, test sharing with and without.

## State-based training plan (October 24, 2026)

This builds on the recorder in [docs/GAME_STATE.md](../GAME_STATE.md). Current data: 2 bot matches, 22,289 ticks (5.9 min). Bots use 44 distinct input masks; the top 12 cover 98.2% of ticks. Each bot changes input 4.9 times a second, with a median hold of 3 ticks.

0. **Collect.** Bot-vs-bot matches across the seven levels (Dummy, Pushover, Easy, Medium, Hard, Extreme, Chosen), starting with one fixed legend pair and stage. Replays don't store bot levels, so we log them ourselves. Convert each match in the offline copy and split by whole match. Untested speed-ups: fast-forward recording, and recording live offline matches in the copy without the replay step. Add current-patch human replays when available.
1. **Policy (behaviour cloning).** Input: the last 128–256 ticks of both players' state (position, velocity, damage, stocks, life state, the raw fields) plus past inputs and the bot level. Output: the next inputs, or a short chunk of them. Score against "repeat last input" and frequency baselines on held-out matches. Then play the policy against CPU levels. That needs a live state stream from the recorder and input delivery to the copy.
2. **World model.** Predict the next tick's state from the current state and both players' inputs. Train on multi-tick rollouts. Test by dreaming forward from real ticks with the recorded inputs, measuring position and damage error at 1, 16, 62 and 250 ticks plus hit and KO accuracy. Compare against constant-velocity and last-state baselines. Train an opponent model (a policy for the other player) alongside it.
3. **Improve with dreaming.** (a) Lookahead: the policy proposes action chunks, the opponent model samples responses, the world model scores the outcomes, and the best chunk is played. (b) Train in imagination: an actor and critic learn inside the world model from real start states. Both are compared against the same behaviour-cloning policy on win rate and stock difference against fixed CPU levels, within the same decision time.

## Getting game state (researched October 24, 2026)

Replays store inputs, setup and KOs, never state; the game re-simulates them, and only on the matching patch. Melee differs because Slippi, a community mod, writes full per-frame state into every replay (`.slp`). HAL's data was a community dump of those replays (~100k growing to 1M+, filtered to 1v1). No public Brawlhalla dataset has per-frame state. Findings by route:

- **`-writestats` launch option (official, no modding).** Writes JSON under `~/BrawlhallaStatDumps` (match-end stats; a `Sequence` of exact per-frame damage and weapon changes; KO times) and `~/BrawlhallaStatsLive/PlayerStatuses.json` (x, y, current damage at about 1 Hz and on damage changes). Per a 9.08 decompile, it runs only while **spectating** an online match, not offline or in replays. Not yet tested on 11.00. Possible use: exact position and damage labels to calibrate a screen reader.
- **Replay viewer (official).** Per 9.08 code, with strings present in 11.00: frame step forward and back, slow motion, fast-forward, hide UI, locked or free camera, and Show Hitboxes, Hurtboxes, Damage and Stun Time. Frame stepping could fix our 199–381 ms timing problem if one step is one simulation tick (our earlier F5/F6 test did not verify this).
- **Screen reading.** A 2026 UMN thesis tracked fighters in 1,000 match videos from YOLOv8 nametag detections plus stage keypoints (data not public). Damage appears only as badge colour; the wiki gives an invertible RGB formula up to about 300. Small Roboflow sets exist (45–651 images).
- **Brawlgym (Windows, modifies the game).** Patches `BrawlhallaAir.swf` per exact hash, launches with `-noeac` and a Steam emulator, and exposes x, y, velocity, damage, action state, stun, dodge, jumps and items. It cannot load replays, and no patch exists for our Mac SWF hash.
- **Other Windows or reverse-engineering tools.** `brawlhalla-dumper` (memory reader, one build). `brawlhalla-sim` (pre-alpha re-implementation: no attacks or stage collision, 10.09 only). Community `.swz` decryptors and decompile dumps.
- **Rules.** Ubisoft's EULA bans reverse engineering, modification, scripts or macros, and emulators. Its Terms of Use ban bots and unauthorized tools. The 16 October 2026 anti-cheat post threatens bans and legal action against tools that "watch the game and press the buttons", which also covers our live agent. Nothing has been patched. Any game modification needs the user's explicit decision first.

A "Slippi for Brawlhalla" would be a private replay-to-state converter: play a current-patch replay in the real game, hook the 16 ms tick, and write each fighter's state. Players would only need to share ordinary replays, converted within the same patch. It requires modifying the game.

**Result, later on October 24:** both routes work on this Mac. The official replay viewer steps exactly one 16 ms tick per F6 press (Route 1). A private, offline, sandboxed modified copy records the game's real per-tick state from ordinary replays, and its inputs and KOs match the replay files exactly (Route 2). Evidence, commands and limits are in [docs/GAME_STATE.md](../GAME_STATE.md).

## What we borrow

- HAL: collect real human replays, validate and filter them, learn an initial policy by imitation, retain action timing, consider action chunks, and evaluate through actual games. Its latest described model consumes structured game state and controller history rather than pixels. Our visual observation pipeline therefore still needs aligned rendered frames. The [current write-up](https://ericyuegu.com/hillclimbing-melee/) reports a 247M transformer, 256-frame history, and 6.5 ms batch-one p95 inference on an RTX 3060 after CUDA graphs. The game is 60 FPS; chunking allows less frequent replanning. These are separate rates. The linked tweet's MP4 is also encoded at approximately 60 FPS (ffprobe: 3016 frames, 50.267 seconds); that is not an inference benchmark.
- Agima: propose actions, imagine consequences, branch across alternatives, act, and ground the next prediction in a new real observation. Its [paper](https://arxiv.org/html/2610.26845) uses one unified omni model for policy and visual prediction. Our initial separate CNN policy and CNN/GRU world model are a smaller modular experiment, not a reproduction of its model.
- Dreaming has two distinct uses to test: (1) use imagined futures to choose actions at inference; (2) improve an actor/critic using imagined trajectories during training. The existing project has a baseline for (1). It does not yet implement (2), a Dreamer RSSM, or adaptive imagination learned through RL.

## Data comes first, with both model paths retained

1. Establish one compatible human replay end to end: parse both fighter IDs, action bitmasks, game version, timestamps, deaths/results; render it using a compatible game build; verify action-to-frame alignment with visible jumps/attacks. Preserve original replay bytes and hashes. Do not alter version bytes to pretend an old replay matches the current physics.
2. Scale collection after that gate. Sources are the user's actual replays, opt-in player archives, and compatible public replay datasets. Ordinary videos can support visual pretraining, but absent actions remain unknown. Replay inputs alone also lack aligned visual observations. Keep matches/players/patches identifiable and split by whole match, not adjacent frames.
3. Train two components from the same verified real-data corpus: an imitation policy predicting controls and an action-conditioned world model predicting future visuals/latents plus outcome signals. Retain both players' action sequences and actual elapsed time. Audit action coverage before squeezing human input masks into the current 12-action vocabulary.
4. Validate world predictions over multiple steps, especially contacts, recovery, deaths, and opponent reactions. Measure prediction uncertainty and divergence; don't reward attractive but wrong generated images.
5. Compare direct policy versus short branching imagination under equal wall-clock decision budgets. Sample several opponent responses rather than assuming a stationary opponent. Execute only the next bounded action/chunk, then reobserve the real game.
6. Add imagined-rollout policy improvement as a separate experiment once model fidelity is adequate. Anchor starts in real replay states, keep horizons bounded, and validate gains in the real game to detect model exploitation. Optional self-play/online RL then supplies fresh data once independent control and resets work.

## Earlier local setup and pilot evidence (historical)

- Existing native input/capture permissions pass. Training movement, jump, and light attack were visually confirmed earlier.
- Couch Party was inspected. `j` advanced Player 1's selection; the second human slot's join prompt did not create a second player. The Mac exposes its built-in keyboard/trackpad, with no connected gamepad found; the user confirmed Mac only. Thus the simultaneous/opposing two-human movement acceptance test cannot yet run. This is not a claim that every Mac route is impossible.
- Separate programmable device routing remains needed. macOS virtual HID has a [dedicated entitlement](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.hid.virtual.device), and Apple's [technical-support response](https://developer.apple.com/forums/thread/812774) notes compatibility checks that can ignore virtual controllers. Accessibility permission alone does not provide a second controller. No Windows worker is available in this session, and none was provisioned.
- Couch Party offers Bot Override. A real 1v1 fight used Bodvar with Medium Bot Override against a Medium Ulgrim CPU. The final result was visually Ulgrim wins. Bots are recorded as bots, not human demonstrations or agent-controlled players.
- `data/bot-fights-2026-10-23/match-001b/` contains 1796 frames over 120.06 seconds, 1795 transitions, a variable-timestamp preview MP4, and validation metadata. Measured capture rate: 14.96 FPS; capture p50 33.59 ms, p95 50.54 ms; maximum frame gap 95.43 ms. Actions, rewards, terminal flags, and phase labels remain unknown. This is a partial match and not directly consumable by the current PPO/world trainers.
- An earlier 154-frame capture stalled when another screenshot process started. Its raw frames are retained as incomplete. Capture requests now time out after five seconds rather than hanging indefinitely; use one native capture process at a time. A subsequent two-minute run completed.
- Found [529 public human replay files](https://github.com/dark-fedora/BrawlhallReplays) totalling about 13 MB, from patches 5.05–5.07. Downloaded a 10-file pilot with source URLs and hashes. The pinned npm parser rejected all 10 with format/version errors. No human replay is yet decoded or aligned, and no bulk training corpus has been claimed. A [newer MIT replay library](https://github.com/allhailcheese/BrawlhallaReplayLibrary) documents 10.09+ support; compatibility with the installed game still needs a real sample.
- Swift build and core checks pass; eight existing pipeline tests and four video-data integrity tests pass. No model training or paid compute was started.

## Observation-only recording

This never activates the game, samples the user's keyboard, or injects controls. Keep Brawlhalla's window available and run a replay or bot fight:

```sh
./bin/brawl-mac watch --out data/NEW_VIDEO_SESSION --seconds 120 --fps 15 --width 512
uv run python python/video_data.py data/NEW_VIDEO_SESSION --export data/NEW_VIDEO_SESSION/transitions.jsonl
```

The exporter validates files and times and preserves unknown actions as null. Complete captures may still contain menus, pauses, and several matches; label and trim them before visual pretraining. Adjacent capture sessions from the same match belong to the same train/validation split. Ctrl-C or termination ends watch; foreground focus loss still stops all actual control and keyboard-recording commands.

To reproduce the human replay format probe:

```sh
npm ci --prefix tools/replay-import --ignore-scripts --no-audit --no-fund
node tools/replay-import/parse.cjs data/replay-pilot-2026-10-23 data/NEW_PARSE_OUTPUT
```

The immediate next gate is one compatible replay decoded and visually aligned. Two independent controllable fighters remain the separate gate for self-play and two-agent counterfactual experiments.

## First data update, October 23, 2026, evening (historical)

The data audit in `docs/DATA_SOURCES.md` supersedes the earlier ten-file-pilot status above: all 529 legacy public replays and 17 additional files (eight unique) are downloaded. A copied local patch 11.00 bot replay is structurally decoded into 1,940 input events and five knockout records. Timestamp units and visual alignment remain unverified; no corpus is training-ready. The raw total is 547 files / 538 unique replays, including the local replay. No model training or control flags were changed.
