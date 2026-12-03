# November 15 size pilot

This is a one-seed learning and cost pilot, before multi-seed confirmation. The [current roadmap](ROADMAP.md) and [research protocol](RESEARCH_PLAN.md) describe the action-policy study. The report remains a separate publication draft; its example graphs are synthetic.

## Status, November 16

All three training runs are complete. Measured offline curves are in [the README](../README.md#measured-learning-curves), with [data and source hashes](FIGURES.md). Live evaluation is paused at the user's request with 802/2,800 validated games: Chosen reference 700, width 256 at 74, width 384 at 14, and width 512 at 14. The balanced validation games are included in those totals.

Width-256 batch 0046 stopped on a recorded/live input parity failure. Its raw games and parity report are retained; they have not been added to the validated denominator. The worker, autoplay, and scheduled task are disabled, and a manual STOP file is present. Review the failure before resuming on the user's request. No new jobs are authorized by this note.

| Width | Final step | Parameters | Checkpoint SHA256 |
| --- | --- | --- | --- |
| 256 | 45,802 | 10,523,656 | `25da241103b0a260ae022af8363bd83bfe4f55eec2a4d40e5c98e5660128c6d2` |
| 384 | 46,287 | 19,024,134 | `8824c2b472116d40ae0ecec075c7ab7f204398cf81ace38ea4af33e70a31d771` |
| 512 | 47,297 | 30,670,853 | `3fd3a5ee4d396e79188e267b5514befd9181f9a2c58451f6d5cf167b6d013a16` |

The immutable comparison plan is `runs/size-pilot-20261115/comparison/plan.json`, SHA256 `d718f57bb9b10a0a619333cffd666a24389328ece6cdec326ca5a311b6daf826`. The final time-budget endpoints above were selected before live outcomes, independently of minimum validation loss. Each width received approximately 1.94 H100 allocation-hours.

Executable schedules now preserve all 700 DEVELOPMENT entries per arm: `schedule-validation.json` (14), `schedule-remaining.json` (686), and `schedule-full.json` (700). Their bytes and hashes remain fixed. The final bank stays sealed. The earlier eight-game width-256 smoke used an intermediate checkpoint and is separate from this comparison.

The finite worker is `experiments/run_size_comparison.py`. It uses an exclusive lock, private E1, one inference CPU thread, 300 fps, recycling every 20 matches, and no automatic restarts. It checks resources every five seconds, permits normal or warning pressure with at least 20% free memory and 25 GiB free disk, and validates setup, sampling, action timing, checkpoint identity, capped matches, and recorded/live inputs.

The legend-lookup and delayed loading-callback repairs were verified separately, with diagnostics excluded from comparison totals. The current private arena is arena2d, SHA256 `a7787a9922d3599b196676838a4d94e3ed15dbff315ebf7039e21c04c59c1cc7`. Both known-reference trajectories matched the earlier recordings. This does not resolve the later batch-0046 input mismatch.

Local execution evidence lives in `comparison/{status.json,validated-games.json,failures.json,manual-pause.json,monitor-status.json}` under the run directory. Aggregate live results only when all four arms have exactly the same 700 valid setup/slot entries. Report W/D/L and stocks for every level; primary mean points average Hard, Extreme, and Chosen with draws worth half. Bootstrap whole setups while retaining both slots, conditional on one training seed per width.

## Original November 15 training allocation

The user requested fresh training today and authorized up to $60 additional compute. The six-hour GPU sequence reserves $36 at a conservative $6/hour, plus a $1 smoke allowance and $2 billing margin. The actual advertised allocation is about $4.58/hour. The campaign guard uses the initial $125.59797257 metered usage plus $60; no further budget increase is assumed. The old November 5 execution hold is superseded by this request, and its record is retained in `runs/size-pilot-20261115/previous-active-training.json`.

| Setting | Pilot |
| --- | --- |
| Temporal widths | 256 / 384 / 512 |
| Parameters | 10,523,656 / 19,024,134 / 30,670,853 |
| Reference | Pooled v6; 8 layers, 8 heads, 64-tick history |
| Predictions | Four independent future-button heads; first head used during play |
| Data | 32,417 train / 1,834 validation / 1,756 test matches |
| Targets | Chosen-controlled perspectives only |
| Sampling | Eligible expert-perspective windows, with recorded mixture retained |
| Effective batch | 128 chunks, 256 ticks, micro-batch 32 |
| Optimizer | AdamW, LR 0.0003; 100-update warmup then constant LR |
| Seeds | Training seed 0 for every width |
| Device | One H100, eight CPU cores, 32 GiB RAM |
| Duration | Up to two allocation-hours per width; six-hour total deadline |
| Checkpoints | About 15, 30, 60, 90 minutes and the stop; last optimizer checkpoint every 2,000 updates |

The fixed long step ceiling is only a safety ceiling; elapsed time stops each arm. A budget stop is expected and does not mean the optimizer converged. Constant LR avoids confusing a short-budget model with a prefix of a much longer cosine schedule. Later budget-specific comparisons must give each size equal tuning opportunity and match the decay schedule to the tested budget.

`experiments/size-pilot-20261115/data-contract.json` freezes whole-match splits, permitted perspectives, recording bytes, and seeds. Every reused match was checked against its recorded metadata and existing overflow exclusions. Loading checks hashes and Chosen identity again. No DAgger, return weighting, attack weighting, or RL data are included. The original recordings remain intact.

There are no Chosen-versus-Dummy demonstrations in this dataset. The reserved bank specifications each contain 50 setups per level and both policy slots. The original seed audit excluded previously audited data and old banks. At submission these were specifications only; executable DEVELOPMENT schedules and runner verification were added for the live comparison described above. A later history sweep still needs common target timestamps and context masking across history lengths.

Plot each checkpoint twice: validation loss against allocation-hours, and against supervised ticks processed. Counts include repeated presentations; the approximately 853 million recorded expert-perspective ticks in the training pool are a separate quantity before masks. Use `timing-from-step-0.json` to offset trainer-log seconds to the wrapper's arm allocation start. Loading, compilation, validation and saving count toward allocation cost. Report live evaluation separately. Do not infer total historical cost from a resumed trainer's last-segment `wall_seconds`.

Validation: 23 policy/data/training tests passed. The H100 smoke completed 128 updates and deployment loading, saving 3,162,175 supervised tick presentations. Smoke validation used only four matches and is not a model-quality result. The deployed sequence has no automatic retry, extension, or overwrite; its absolute deadline is November 15, 07:21:54 Eastern.

The detached submission and immutable input are saved in `runs/size-pilot-20261115/pilot-submission.json`. Progress and checkpoints are under `/vol/runs/size-pilot-20261115/` on the `brawl-lab-state` Modal volume. Each arm has native W&B tracking. The read-only `status` function in `cloud/size_pilot.py` returns current progress. The launch script refuses a duplicate submission and requires the smoke result before the main pilot.

Literature: [Li et al. (2020)](https://arxiv.org/abs/2002.11794) show that larger NLP transformers can reach target loss in fewer steps, sometimes offsetting their higher step cost. [Hoffmann et al. (2022)](https://arxiv.org/abs/2203.15556) study model size and training duration jointly under compute limits. Neither establishes a token-to-parameter rule for this game policy.
