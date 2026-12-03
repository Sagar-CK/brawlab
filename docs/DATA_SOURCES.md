# Gameplay data sources and verified local results

Research date: October 23, 2026, America/New_York. Verification timestamps use UTC. The machine-readable inventory is [`content/data-catalog.json`](../site/content/data-catalog.json). Its `trainingReady` flag means ready for this project's verified, observation/action-aligned training pipeline; every entry remains `false`.

## Latest implementation results

The executable replay-to-model workflow and detailed measurements are in [LOCAL_RESULTS.md](LOCAL_RESULTS.md). The current raw total is **548 files / 539 unique replays / 13,459,059 bytes**. The current strict decoder reads **538 unique replays containing 2,425,405 input events**. All training-ready flags remain false.

- Formats 196/197/198: 528 of 529 old public replays decoded, with 2,391,508 input events. Older settings remain opaque. One Kung Foot replay has an input entity missing from the roster and remains rejected.
- Format 263: all eight unique patch 10.04 replays decoded, with 30,223 input events.
- Format 271: two local bot replays decoded, with 3,674 input events. The second is `[11.00] SmallBrawlhaven.replay`, 8,636 bytes, SHA-256 `564b7b2ae903c2214aa4b8ea7cd74c0f6d8224d443047e16fe7de2d238279822`.

Full exports are in `data/derived/public-legacy`, `data/derived/public-10.04`, and the two local match directories. The current decoder is `brawl_lab/replay_format.py` with a strict legacy adapter. It preserves the MIT licenses of both format references. The original one-file decoder and its saved verification records remain unchanged.

The second game was visibly Hard Bot Override Bodvar versus a Medium Xull CPU. Bodvar won. Two complete replay renders now yield 6,337 provisional frames, with estimated timing uncertainty of 381 and 199 ms. No reward labels or verified action alignment are claimed. Four exploratory models trained locally on MPS, with poor baseline results. No uploads or paid resources were used.

The following source descriptions retain the original download and first-decode evidence. Statements about the initial parser failure describe that earlier attempt; the new strict reader supersedes it.

## Downloaded native Brawlhalla replays

- **dark-fedora: 529 files, 13,098,677 bytes, 529 unique hashes.** All `.replay` files at [commit `9c7f1eb9150d5f09e724ab233caf6b56a17abe31`](https://github.com/dark-fedora/BrawlhallReplays/tree/9c7f1eb9150d5f09e724ab233caf6b56a17abe31) are in [`data/raw/public/dark-fedora/replays`](../data/raw/public/dark-fedora/replays). Filename patch counts: 5.05 = 24, 5.06 = 275, 5.07 = 230. This is the complete pinned tree, not a sample. The author describes a personal replay collection; human-control provenance has not been independently checked.
- **Additional Workspace-BRAT corpus: 17 source paths, 341,790 bytes, eight unique replays / 167,505 unique bytes.** All `.replay` paths at [commit `ce6fcea1c7b9163e0ef903a6511a58f42c0e85d6`](https://github.com/Anton1P/Workspace-BRAT/tree/ce6fcea1c7b9163e0ef903a6511a58f42c0e85d6) are in [`data/raw/public/anton1p-workspace-brat/replays`](../data/raw/public/anton1p-workspace-brat/replays). All filenames say patch 10.04. The repository repeats eight replay binaries in two directories, with a further duplicate test fixture. Source paths are preserved; these are eight unique examples, not seventeen independent matches. Some files are very short, and complete-match status is unverified.
- **Local bot replay: one file, 9,956 bytes.** [`data/raw/local/bot-vs-bot-2026-10-23`](../data/raw/local/bot-vs-bot-2026-10-23) contains a byte-identical copy of `~/BrawlhallaReplays/[11.00] Eternity'sEnd.replay`. SHA-256: `37e83a9c25dbc102a5f032a6dd6c65a7c3420e018ee256434ceabe7464ede6c4`. The original was only read. The user identifies it as the 18:48 bot-vs-bot match associated with the existing capture.

**Current raw storage total: 548 files, 13,459,059 bytes. Deduplicated: 539 replays, 13,284,774 bytes.** These totals exclude derived JSON, source metadata, parser code, video captures, and the ten existing pilot copies. The public part alone is 546 files / 13,440,467 bytes. The pilot is a subset of dark-fedora and remains untouched at [`data/replay-pilot-2026-10-23`](../data/replay-pilot-2026-10-23).

Each raw collection has `source-manifest.json` and `SHA256SUMS`. Public collections also preserve the full, untruncated `source-tree.json`; manifest entries include exact commit-based URLs, original paths, sizes, SHA-256 hashes and Git blob SHA-1 hashes. Manifests deliberately exclude retrieval-time fields so reruns produce identical bytes. The downloader refuses differing existing files or manifests and rejects an unexpected file count, truncated tree, hash mismatch, unsafe source path, or a corpus exceeding the explicit size bound. The manifests are immutable records of these revisions, not tracking manifests for a moving branch.

All 548 raw files passed zlib envelope integrity checks. Separate record-level checks now decode 538 unique replays; the remaining unique replay is explicitly rejected. Neither public repository's inspected tree contains a license file; public availability alone is not a verified dataset reuse license.

## First local 11.00 decode (preserved evidence)

The [MIT BrawlhallaReplayLibrary](https://github.com/allhailcheese/BrawlhallaReplayLibrary/tree/a4d6a6615af64b1b1951bbdd7d345a72a9c5317b) documents patch 10.09+ support. Its complete source is pinned at `a4d6a6615af64b1b1951bbdd7d345a72a9c5317b` in [`data/vendor/BrawlhallaReplayLibrary`](../data/vendor/BrawlhallaReplayLibrary), with an upstream file/hash manifest and license. It bundles no replay dataset.

.NET 8 was absent. [`scripts/data/decode_modern_replay.py`](../scripts/data/decode_modern_replay.py) is a read-only Python port of that source, including the upstream XOR mask, record layout, input flag definitions and game-data checksum. It uses only Python's standard library. No game, renderer, trainer, or replay writer was run. The native .NET implementation was not executed, so cross-runtime equivalence is not claimed.

Outputs are in [`data/derived/local-bot-vs-bot-2026-10-23`](../data/derived/local-bot-vs-bot-2026-10-23):

- `decoded.json`: complete decoded objects, raw event order, roster, settings, input masks and validation flags.
- `inputs.jsonl`: **1,940 input records** with source hash, entity ID, raw timestamp, 14-bit mask and upstream flag names. Entity 1, BÖDVAR, has **982 records**, of which 596 are nonzero; entity 2, ULGRIM, has **958 records**, of which 595 are nonzero. Records are input-state events, not rendered frames or a dense frame-by-frame action array.
- `events.json`: **five knockout-face records**, other-face field and the raw match result. In chronological order: ULGRIM at 53,584; BÖDVAR at 135,008; BÖDVAR at 154,144; ULGRIM at 161,424; BÖDVAR at 229,888. These numbers are unconverted replay timestamps. The source stores these knockout records in reverse chronological order; `decoded.json` and `events.json` preserve that order.
- `parse-report.json`: format version **271**, level ID **46**, offline-game header, three starting lives, one hero per entity, result length **229,888 raw time units**, and raw result values `{1: 2, 2: 1}`. Those values are retained under the upstream `scores` name; their interpretation as placement/score is not independently established.
- `verification-report.json`: structural checks, provenance caveats and four rejected corruptions. `initial-footer-probe.json` preserves the first, unsuccessful strict footer probe for auditability.

The game-data checksum is **65**, matching the computed value. The full zlib stream, mandatory record types, unique entity references, chronological nonnegative input times, end marker, zero padding, and complete decompressed payload consumption (10,450 bytes) pass. Four in-memory corruptions (truncated zlib, trailing compressed data, altered game-data checksum, and nonzero end padding) are rejected. The saved JSON/JSONL is checked against a fresh parse.

The initial probe expected the extra second end marker and version/magic footer emitted by the library's **writer**. This native game file instead ends with one end marker and six zero padding bits. Upstream `Replay.Load` itself stops at the first end marker. The final decoder explicitly accepts this complete native ending or the library-writer ending, and rejects unexplained trailing bytes. `footerPresent` is `false`; no nonexistent footer is reported as validated. No checksum was disabled, version rewritten, or replay byte changed.

Two provenance limitations matter:

- **This is bot-vs-bot data.** Both decoded `isBot` bits are false even though the user and capture notes establish Bot Override BÖDVAR versus CPU ULGRIM. Retain the raw bits for diagnosis and retain the bot provenance; do not relabel this as human demonstrations.
- **It is not aligned training data.** Raw timestamp units and the mapping to capture uptime/video frames remain unverified. Input records extend beyond the result's raw end time (BÖDVAR to 229,936; ULGRIM to 232,352), so do not assume every input lies inside active match time. No positions, damage trajectory, rewards, dense simulation states, semantic attack outcomes, or action-to-video alignment were reconstructed.

The existing [`match-001b`](../data/bot-fights-2026-10-23/match-001b) capture remains 1,796 frames / 1,795 transitions over 120.06 seconds at roughly 14.96 capture FPS. Per-frame actions, rewards, terminal flags and gameplay phase labels remain unknown. The earlier 154-frame interrupted `match-001` capture is the same match. Keep both video captures and the native replay in one dataset split. Their original manifests and notes were not rewritten to imply alignment.

## Original legacy parser attempt (historical)

The existing pinned `brawlhalla-replay-reader@1.0.3` probe failed **all ten** pilot samples: nine second-version-check mismatches and one end-of-stream error. The original evidence is [`data/replay-pilot-parsed-2026-10-23/report.json`](../data/replay-pilot-parsed-2026-10-23/report.json). That initial task did not decode the older files. The later version-specific reader now decodes 528 legacy files and all eight unique patch 10.04 files, as reported above.

The initial download task left the game and model code untouched. The subsequent implementation changed local code, collected another bot game, and trained exploratory models. Original replay bytes remain unchanged; no version bytes were rewritten, and no uploads, paid compute, or commits were made.

## Additional source search and reference datasets

The bounded search examined six GitHub repository queries, an empty public Hugging Face dataset-name search for `brawlhalla`, general web discovery, and **23 complete pinned repository trees**. Query responses and tree evidence are in [`data/research-2026-10-23`](../data/research-2026-10-23), summarized by `search-inventory.json`. Only dark-fedora and Workspace-BRAT contained `.replay` files among these inspected trees. This is a bounded search result, not a claim that no other corpus exists.

- [janu000/brawlhalla-rl-agent](https://github.com/janu000/brawlhalla-rl-agent/tree/32e6400cbc0a6867d1d8b9b27c2d612d385415fd) has collection/training code but no released episode/replay payload in its inspected tree. The inspected parser, AI-agent, dumper, tracker and simulator repositories are code sources, not automatically datasets. [brawlhalla-sim](https://github.com/NickTacke/brawlhalla-sim/tree/14928327bbe24e3b3ae202cd25be1c97fa5d5ff0) includes synthetic test builders; these are not actual-game recordings.
- [Brawltome's replay-upload proposal](https://github.com/NickTacke/brawltome/issues/116), [Yarralytics](https://yarralytics.bh/), and [Jextracker](https://jextracker.com/) provide app/statistics/upload leads. No public bounded dataset archive or direct `.replay` link was found in the fetched tracker landing HTML. No app was installed and no login, upload, or syncing was attempted. The [official Brawlhalla API](https://dev.brawlhalla.com/) is a statistics source, not a verified input-stream corpus.
- **[HAL MDS](https://huggingface.co/datasets/ericyuegu/hal-mds-dataset)** is a verified **Melee** dataset. Its publisher describes about 1.3 million Slippi-derived games with structured per-frame state and both players' controller inputs. Hub revision `46ca723efd1de791c06300ed62c9278ecdb2f34a` reports `usedStorage=172364400033`, no access gate, and license `other`. This API field is repository storage, not a measured payload download size. Only its card and metadata were retained.
- **[MIRA / Rocket Science](https://huggingface.co/datasets/kyutai/rocket-science)** is the **Rocket League** dataset linked by the [official MIRA repository](https://github.com/mira-wm/mira). Official documentation describes synchronized four-player video, keyboard actions, events and physical state. Hub revision `a248fc918baa93389e3242fefba193f1bfb0474a` reports `gated=auto`, CC BY-NC-SA-4.0, and roughly 7.99 TB repository storage. An unauthenticated raw-card request returned HTTP 401; the public API and official repository documentation verified the reference. No access terms were accepted and no gameplay payload was downloaded.
- **[Agima's official resource index](https://github.com/Agentic-Imagination/Agima/blob/main/docs/checkpoints.md)** links action-chunk training and evaluation datasets for **Sokoban, Maze2D, Pacman and PushT**. Its [dataset manifest](https://github.com/Agentic-Imagination/Agima/blob/main/docs/artifacts/datasets.json) has 59 artifact entries with pinned revisions and file hashes; documentation advertises 11 evaluation datasets. Four representative K=3 CoT training datasets were independently verified through their public Hub metadata: [Sokoban](https://huggingface.co/datasets/novastar111/sokoban_easy_cot_chunk_k3_train), [Maze2D](https://huggingface.co/datasets/novastar111/maze2d_easy_cot_chunk_k3_train), [Pacman](https://huggingface.co/datasets/novastar111/pacman_braidthin_cot_chunk_k3_train), and [PushT](https://huggingface.co/datasets/novastar111/pusht_cot_chunk_k3_train). All four report CC BY-NC-4.0, no gate, and multi-GB storage. Only reference metadata was saved; no shards or checkpoints were downloaded. The [Agima paper](https://arxiv.org/abs/2610.26845) is a separately classified method reference, not a dataset.

HAL, MIRA and Agima are useful methodological references but supply no Brawlhalla samples here. `files`, `bytes` and `localPath` are `null` for reference-only dataset entries; metadata snapshots are not counted as downloaded gameplay. Counts in video/code/derived catalog entries describe that entry's files, and must not be summed as unique replay counts. Filename patch labels are distinguished from the binary format version.

## Reproduce and verify

For the original download and single-file decode commands, Python 3.10+ and `curl` are sufficient. The current multi-version CLI uses the project environment installed by `uv sync`; see [LOCAL_RESULTS.md](LOCAL_RESULTS.md):

```sh
python3 scripts/data/download_replays.py

python3 scripts/data/download_replays.py \
  --repo Anton1P/Workspace-BRAT \
  --commit ce6fcea1c7b9163e0ef903a6511a58f42c0e85d6 \
  --name anton1p-workspace-brat --expected-count 17

python3 scripts/data/decode_modern_replay.py \
  "data/raw/local/bot-vs-bot-2026-10-23/[11.00] Eternity'sEnd.replay" \
  data/derived/local-bot-vs-bot-2026-10-23

python3 scripts/data/verify_data.py
```

Add `--verify-only` to either downloader command to check the existing pinned corpus completely offline. Default downloads are bounded to 100,000,000 raw bytes per source, 30 MB per source-tree response, each replay's pinned byte size, eight concurrent requests, and finite timeouts/retries. Existing replay files are compared and retained; a mismatching manifest/file fails instead of being replaced. The preserved vendor snapshot supplies the modern decoder's format constants. Its MIT notice is also in `scripts/data/LICENSE.BrawlhallaReplayLibrary`.

[`data/research-2026-10-23/verification.json`](../data/research-2026-10-23/verification.json) records measured totals, per-source counts and manifest hashes, zlib/hash verification, original/pilot preservation, decoder corruption checks and catalog schema validation. The baseline covers all twelve files in the pilot directory plus the user's original local replay. The integrity audit also verifies the vendor's source hashes and regenerates the local parse in memory.
