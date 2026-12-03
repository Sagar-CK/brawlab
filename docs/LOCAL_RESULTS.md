# Local implementation and measured results

October 23, 2026, New York; files recorded after midnight use October 24 UTC. Tested on this Apple M5 Pro Mac with 24 GiB memory. Everything ran locally. No cloud resources or uploads were used.

The replay-to-model pipeline now runs end to end with explicitly provisional alignment. It reads real replay inputs, renders compatible matches in Brawlhalla, estimates their timing from the replay clock, preserves both players' controls, splits whole matches, trains models on the Mac GPU, and compares predictions with simple baselines. **It has not produced a useful fighting agent or demonstrated a benefit from imagination.**

## Data collected and decoded

| Stage | Verified amount | Meaning |
| --- | ---: | --- |
| Raw replay files | 548 files, 539 unique; 13,459,059 bytes | Includes the public downloads and two local bot matches; duplicate public paths are retained |
| Structurally decoded | 538 unique replays | 528 old public replays, eight patch 10.04 replays, two local patch 11.00 replays |
| Decoded inputs | 2,425,405 events | Timestamped changes to 14-bit button masks; not that many image/action training examples |
| Newly captured images | 10,015 | Two replay renders and one live bot-fight recording, with menus/results retained in the raw captures |
| Provisional visual exports | 6,337 frames; 6,335 transitions | Two independent bot matches, each assigned wholly to one split |
| Verified training-ready matches | 0 | Inputs have not been independently matched to visible events with sufficient timing precision |

The old public archive contributes 2,391,508 input events; patch 10.04 contributes 30,223; the two local games contribute 1,940 and 1,734. Public player skill and human control remain unverified. The local games are known bot-vs-bot matches, even where the replay's `isBot` flags say false.

The decoder supports binary formats 196, 197, 198, 263, and 271. It checks the complete compressed stream, record boundaries, repeated versions where present, game-data checksum, input ordering, entity references, end markers, and padding. Older settings remain opaque bits. It does not reconstruct positions, velocity, hitboxes, or physics. MIT attribution for both format references is in `brawl_lab/LICENSE.*`.

`[5.06] KungFootArena.replay` remains rejected because it contains inputs for entity 5, which is absent from its player roster. This could represent an unsupported game-mode entity; it is not proof that the source file is corrupt. The original bytes are retained. See [the complete audit](../data/research-2026-10-23/final-decoder-audit.json).

## Live collection

| Capture | Frames | Wall time | Measured capture FPS |
| --- | ---: | ---: | ---: |
| Eternity's End replay, 1x | 2,869 | 250.04 s | 11.47 |
| Small Brawlhaven live bot match | 3,098 | 206.56 s | 15.00 |
| Small Brawlhaven replay, 0.5x | 4,048 | 270.04 s | 14.99 |

The second game was Bodvar with Hard Bot Override versus a Medium Xull CPU. Bodvar won with three stocks remaining. Its independent native replay is saved alongside the earlier Medium Bodvar versus Medium Ulgrim game. The live recording includes the result screen; it was intentionally stopped after the replay was written. These are two matches, not three independent episodes.

Native replay controls now support guarded F5/F6 requests in `serve-replay`. These were exercised in the open game, but one key press is **not verified as one consumed simulation step**. Repeated images and capture delay prevent treating that interface as deterministic frame stepping. The gameplay transport remains separate and retains its focus and Escape guards.

## What the alignment does and does not establish

`bin/brawl-ocr` reads the saved replay toolbar with Apple's Vision framework. The exporter checks that OCR covers each capture frame, that the visible replay filename and duration agree with the selected file, and that capture notes bind the operator-reviewed source SHA-256. This is an operator-supported identity check, not an engine-attested hash.

Second-boundary observations fit the capture clock to the replay clock. The fitted rates are 1,000.043 and 474.816 raw milliseconds per capture second. The latter is slower than exactly half speed, which is why the exporter uses measured timing. It estimates timing uncertainty of **381 ms** and **199 ms**, respectively. These are estimates, not guaranteed bounds or independently verified action alignment.

For policy training, any button that changes within that uncertainty interval is masked out. Only **8.3%** and **20.9%** of nominal active button targets survive. That removes many short attacks and jumps, so a high fraction of known labels does not mean useful action coverage. World-model controls retain their complete event order and durations but share the provisional time mapping. No reward or terminal labels are invented from knockout markers.

Exports remove the window title and the entire future-revealing replay timeline, resize frames to 128 × 72, retain four-frame histories, and store both players' 14-bit controls. The policy predicts four button masks at 64 ms offsets. The world model receives every input change between image times, with its duration. These controls are separate from the older 12-action live PPO interface; replay checkpoints cannot silently be used as its policies or planners.

The latest exports and split are in [data/visual/identity-reviewed](../data/visual/identity-reviewed). The directory name refers to the checked capture identity, **not** verified action timing. All exports still have `training_ready=false`. Training requires `--allow-provisional`; output paths refuse overwriting prior runs.

## Held-out model results

Each model trained for 300 updates with AdamW at 0.0003 on MPS. Training used Eternity's End; evaluation used the independent Small Brawlhaven match. The policy has 5,130 training and 7,528 validation samples; the three-step world model has 2,563 and 3,762. Neighboring frames are correlated, so those sample counts do not substitute for more independent matches.

| Policy test | Held-out button cross-entropy, lower is better | Active-button F1, higher is better |
| --- | ---: | ---: |
| Training-only per-player action frequencies | 0.03859 | Not evaluated at a threshold |
| Ordinary behavior cloning | 0.06273 | 0.000 |
| Behavior cloning with active-button weighting | 0.06053 | 0.095 |

The unweighted model predicts no active buttons at the 0.5 threshold. Weighting restores some activity, but both policies have worse cross-entropy than the simple frequency baseline. F1 is measured only on the surviving labels; masked actions are not counted as correct.

| Three-step visual prediction | Held-out pixel MSE, lower is better |
| --- | ---: |
| Repeat the last real frame | **0.0023773** |
| Model with both players' controls | 0.0024044 |
| Independently trained model without buttons | 0.0024015 |

Pixels are scaled to [0, 1]. The last-frame baseline remains best. Controls do not improve the measured result. This test covers one held-out bot matchup and map, with imperfect alignment and mostly static pixels; it is not a broad test of world models. The validation match was also used for development, so it is not an untouched final test set.

![Three high-motion prediction examples](../runs/replay-review-002/predictions.png)

These examples are selected for large image changes within three separate time ranges. The metrics above use the whole held-out dataset. Prediction remains close to the last frame and fails to follow the real camera and fighter motion.

Training-loop time was 3.18 s for ordinary cloning, 3.01 s for weighted cloning, 8.60 s for the conditioned predictor, and 8.39 s without buttons. These exclude dataset loading and evaluation. Synchronized batch-one **prediction plus loss computation** had p95 of 3.62, 3.46, 6.89, and 6.56 ms respectively. Those are not pure inference or live end-to-end decision times. No gameplay win rate was measured.

Checkpoints and complete metrics use the `checkpoints/replay-*-heldout-002` prefix. Earlier smoke tests and first baselines remain available under `001`. A checkpoint loader preserves compatibility with those older architectures.

## Reproduce locally

Use fresh output names. Existing evidence is never replaced by these commands.

```sh
uv sync --python 3.12
bash build.sh
uv run brawl-lab replay-audit --data data/raw --out data/NEW_AUDIT.json
uv run brawl-lab replay-decode --data data/raw --out data/NEW_DECODE
```

For a newly rendered replay, keep its toolbar visible while playing and use one native capture process. Run OCR only after the capture finishes, to avoid competing for CPU or reading an incomplete event log:

```sh
./bin/brawl-mac watch --out data/NEW_RENDER --seconds 270 --fps 15 --width 1280
./bin/brawl-ocr data/NEW_RENDER/events.jsonl data/NEW_RENDER/ocr.jsonl
```

Place `notes.json` in that capture directory after checking the selected replay. It must contain `replay_sha256`, `identity_reviewed: true`, and the observed `controller_provenance` such as `bot_vs_bot`. Checking the filename is not sufficient to establish human control. The existing notes provide examples. Then export with the intended playback speed:

```sh
uv run brawl-lab replay-export --capture data/NEW_RENDER \
  --replay 'PATH_TO_MATCH.replay' --controllers bot_vs_bot \
  --playback-speed 0.5 --out data/NEW_VISUAL.npz
uv run brawl-lab replay-split --data data/MATCH_A.npz data/MATCH_B.npz \
  --seed 0 --out data/NEW_SPLIT.json
```

To repeat the measured models on the existing split:

```sh
uv run brawl-lab train-bc --split data/visual/identity-reviewed/split.json \
  --out checkpoints/NEW_BC.pt --device mps --epochs 3 --batch-size 32 \
  --max-updates 300 --allow-provisional
uv run brawl-lab train-bc --split data/visual/identity-reviewed/split.json \
  --out checkpoints/NEW_BC_BALANCED.pt --device mps --epochs 3 --batch-size 32 \
  --max-updates 300 --balance-buttons --allow-provisional
uv run brawl-lab train-replay-world --split data/visual/identity-reviewed/split.json \
  --out checkpoints/NEW_WORLD.pt --device mps --epochs 3 --batch-size 16 \
  --max-updates 300 --horizon 3 --allow-provisional
uv run brawl-lab train-replay-world --split data/visual/identity-reviewed/split.json \
  --out checkpoints/NEW_ACTION_FREE.pt --device mps --epochs 3 --batch-size 16 \
  --max-updates 300 --horizon 3 --action-free --allow-provisional
uv run brawl-lab replay-review --data data/visual/identity-reviewed/match-002.npz \
  --checkpoint checkpoints/NEW_WORLD.pt --action-free-checkpoint checkpoints/NEW_ACTION_FREE.pt \
  --out runs/NEW_REVIEW --allow-provisional
```

## Checks and remaining work

The Swift builds and native core checks pass. Python tests cover clock discontinuities and half-speed rendering, unknown input masks, brief input sequences, whole-match split rules, capture identity mismatches, corrupted streams in all five installed formats, CPU/MPS pooling and gradient agreement, model updates, and checkpoint loading. The pinned raw files and prior pilot evidence remain unchanged. Exact final verification counts are recorded in [final-checks.json](../runs/local-implementation/final-checks.json).

The remaining gates are concrete:

1. Independently match visible jumps and attacks to replay inputs closely enough to retain short actions. Clock fits alone have not passed this gate. Collect compatible human replays with known control sources once this works.
2. Check stock changes, match endings, fighter identity, and reset behavior. Knockout timeline markers were observed before the visible elimination and are not used directly as rewards.
3. Establish independent programmable control of two fighters. Both keyboard layouts currently reach the same fighter in the tested Mac setup.
4. Collect more independent matches and an untouched test set, then improve models beyond the simple baselines. Only then is reward-scored planning or learning an actor/critic from imagined outcomes justified.

The existing live PPO and lookahead code remains gated. Learning a policy inside imagined rollouts is still unimplemented. Adding random or unverified rewards to claim that experiment ran would not test the research question.
