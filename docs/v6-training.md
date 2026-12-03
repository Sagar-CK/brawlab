# Entity policy: implementation and training setup

> Historical November 3–5 recipe and launch record. The current study is the [three-width pilot](size-pilot-20261115.md), whose training is complete and live comparison is paused. Statements below about running jobs, budget approvals, and queues describe that earlier execution; do not use them to resume it. See the [current roadmap](ROADMAP.md).

Implemented on November 3, 2026. The overnight continuation on November 4 was interrupted by GPU preemption; its replacement failed because the sequence directory already existed. A full checkpoint survived at step 64,000. At 11:11 AM Eastern, training was submitted again after repairing orchestration, with the original trainer, optimizer, learning-rate schedule and data. Entity pretraining is now complete and teacher fine-tuning is running. The user has approved a $150 November monthly metered cap, a $145 safety stop, and bounded checkpoint continuations to finish both architectures. The pooled control is queued through a cloud coordinator, and local match evaluations are deferred. No completed arena result establishes the entity model's quality.

## Architecture

`brawl_lab/state_v6.py` encodes each fighter, item, active power, moving platform, stage collision surface, and the world state separately. Two entity-attention layers are 256 wide, with eight heads. The updated fighter and world tokens form a 512-wide frame summary. Eight temporal layers then predict the same 1,024 button combinations at four future ticks as v5. Live play executes the next-tick prediction and observes again.

Character, equipped weapon, move and power identities have learned embeddings. Equipped weapon identity comes from the game's own character/weapon table and the recorded held-kind/held-slot fields. No tactical distance features, timing gate, or world-model planner were added. Static collision lines are joined to the recorded stage; moving collision lines receive their platform's recorded offset.

The temporal windows are `[5, 5, 5, 5, 5, 5, 5, 4]`. Their total receptive field is `1 + sum(window - 1) = 32` ticks, about half a second. This is the efficient local-attention revision discussed after the original diagram. It has different connections from recomputing a dense 32-tick window at every decision. Training scores many ticks in one pass; cached live inference has the same outputs and cannot retain observations beyond this limit.

The comparison model sums independently encoded objects by category before combining them with a dense network. It sees the same facts, game tables, temporal architecture and action targets. Extra dense capacity gives it 30,670,853 parameters versus the entity model's 30,669,952, a difference of 901 parameters (0.003%). This tests entity attention against pooling at approximately equal parameter count. Historical v5 is an additional reference, since its input encoding and history differ.

## Data readiness

The existing raw `.npz` recordings inside Modal's `/v3` tar shards are reusable. No large upload or dataset-wide recollection is needed. The lookup bundle at `data/state/v6-assets.json` was built from local game tables for build `b4352ef2a1c9`. It contains weapon mappings and stage geometry, with source hashes. Modal receives this small private bundle, and checkpoints carry it for local inference. It remains outside Git.

The complete local inventory was checked for field schemas, array shapes, game build, geometry camera bounds, recorder overflow and duplicate game setups across splits. Every recording's bytes were hashed. Full input conversion was additionally checked on a sample spanning all 70 legends and 13 stages. This inventory check does not claim that every recorded value or every field's game meaning has been independently verified.

The audit found recorder overflow in 7 of 79,527 collector matches and 14 of the frozen 15,717 teacher matches. The recorder retained four active powers per fighter while a fifth existed, for 42 ticks in total across these 21 matches. `experiments/v6-data-exclusions.json` excludes the entire affected matches for both experiment arms. Original recordings stay intact. The resulting sources contain 79,520 collector matches and 15,703 teacher matches, including their held-out splits. Unknown overflow elsewhere fails loudly instead of silently truncating it.

The prepared teacher stage uses the historical, frozen teacher sets; the last two use `manifest-r14.json`. These are sufficient to run the architecture comparison. New rollouts should follow architecture selection to obtain teacher corrections on states the new policy reaches. Future recorder revisions should increase active-power capacity and test collector/arena parity together. Recovering the fifth power in the excluded recordings requires new logging and collection. Actual hitbox/hurtbox shapes are still an optional observation extension needing separate validation.

## Training and evaluation

`brawl_lab/train_v6.py` trains from scratch, or starts a teacher stage from a v6 checkpoint with `--init`. A v5 checkpoint cannot initialize this architecture. `--resume` restores optimizer, schedule, RNG, progress and the next indexed batch; changes to fixed training settings, data fingerprints, game tables or implementation source are rejected. Each run saves its source files, configuration, dataset fingerprints, checkpoints and JSON metrics.

Both arms use the same seed and indexed batches regardless of worker timing. The normal effective batch is 128 chunks of 256 ticks; micro-batches of 32 accumulate into one update. For mid-match chunks, the first 31 ticks provide context only. Missing teacher labels are masked rather than replaced with the policy's own action. Four prediction horizons receive weights `1, .5, .5, .5`. The first sequence uses ordinary imitation loss; the optional attack-outcome term defaults to zero.

The pilot is the first 1,000 updates of full pretraining, with the same 119,467-update learning-rate schedule and 1,707-update warm-up. `--stop-after-step` pauses at an absolute update without changing the schedule. Resume restores the optimizer, scheduler, random state and next indexed batch. The pilot uses the full pretraining run name, so its work is retained when continuing. It is still in warm-up: use it to check correctness and cost, not to select an architecture by early wins. Compare later checkpoints at equal training exposure. There is no automatic quality-based stopping rule.

The full recipes aim for approximately the historical target exposure: 119,467 pretraining updates, then 43,520 teacher-stage updates with a 25% teacher mixture. These counts account for the changed burn-in length. They are proposed experimental budgets, not demonstrated convergence requirements. Compare the actual supervised target counts as well as elapsed time.

Validation chooses the checkpoint with the lowest next-action loss, using held-out teacher loss during the teacher stage. Both arms use identical validation chunks and checkpoint frequency. There are two fixed arena banks:

- `experiments/v6-eval-development.json`: the 270 game setups from historical schedule seeds 0, 1 and 2.
- `experiments/v6-eval-final.json`: 270 new setups, reserved before training and checked against known collector and teacher game seeds. Training rejects a reserved seed if encountered.

`experiments/v6_eval.py` runs every supplied checkpoint on the same bank, opponent levels, sampling settings, device and arena copies. Run development comparisons while selecting the architecture, then use the final bank after choices are fixed. Re-run any historical v5 reference through the same runner. One training seed is a first comparison; use multiple training seeds before claiming a stable architecture improvement. Compare paired game outcomes and uncertainty, not just aggregate win percentages.

## Commands

Generate the private game-table bundle when setting up another checkout:

```sh
.venv/bin/python -m brawl_lab.v6_assets \
  --heroes /Users/sagarck/BrawlLabState/rawdata/1002956_768519fb/23.txt \
  --levels /Users/sagarck/BrawlLabState/rawdata/187588_8aec2d39/8.txt
```

Run tests and inspect the paired pilot commands:

```sh
.venv/bin/python -m pytest -q
.venv/bin/python experiments/v6.py --phase pilot
```

Launch the first 1,000 updates of each arm's full pretraining schedule, with an explicit per-job timeout and the existing $100 monthly metered-spend check:

```sh
.venv/bin/python experiments/v6.py --phase pilot --launch --timeout-minutes 20
```

After the pilot, continue with `--phase pretrain --resume`, then start `--phase sft` after pretraining finishes. Use `--phase pretrain` without `--resume` only when starting from scratch. Select `--variant entity` or `--variant pooled` to run one arm. The script prints commands unless `--launch` is supplied. A job approaching its timeout checkpoints and stops; use the same recipe with `--resume` to continue. If a pilot times out before step 1,000, use `--phase pilot --variant entity --resume` (or `pooled`) to finish that arm's pilot. No automatic retry loop can multiply the spend. Full-stage timeouts and current monthly headroom need to cover the selected run. Changing the full step count or warm-up on resume is rejected; a separate short run with a compressed schedule is not an interchangeable starting point.

A direct GPU smoke test checks pretraining, teacher initialization, mixed data, and loading saved checkpoints through the arena loader:

```sh
modal run cloud/modal_v6.py --action smoke --name v6-smoke-NEW --timeout-minutes 8
```

After fetching the chosen checkpoints, print or execute the matched arena commands:

```sh
.venv/bin/python experiments/v6_eval.py entity=/path/entity.pt pooled=/path/pooled.pt
# Add --launch to run; add --suite final only after choices are fixed.
```

## Weights & Biases tracking

W&B logging runs natively inside the GPU training process. Modal training jobs automatically use the existing `wandb` secret and `sagarck/brawl-lab` project, group `v6`. The checkpoint stores the W&B run ID, which is restored on resume. Local training can enable the same integration with `--wandb-project brawl-lab --wandb-entity sagarck`.

The trainer logs training and validation losses, action-change metrics, learning rate, gradient norms, throughput, allocated GPU memory, configuration and data fingerprints. W&B also collects system statistics from the actual GPU container. Recordings and checkpoint weights stay on the volume. Adding tracking to an existing checkpoint backfills recorded metrics through that checkpoint's step. Arena wins are separate evaluations and are not inferred from prediction accuracy. There is no separate metrics relay.

## Historical cloud training, November 4

The original entity plan is `runs/v6-audit/cloud-only-20261104/plan.json`; current IDs are in `runs/v6-audit/active-training.json`. It resumed entity pretraining from 64,000 to 119,467 updates, then began 43,520 teacher fine-tuning updates. Both stages share the original 500-minute limit. At submission, November spending was $44.19231465 metered and $13.59 billed. That immutable plan records the then-current $100 cap, $95 stop and $50 reservation; these budget limits have since been superseded by the approved $150/$145 limits below.

Orchestration now persists one absolute deadline, resumes full checkpoints after platform replacement, and skips completed stages. Ordinary trainer failures remain terminal. A checkpoint watcher requests a volume commit within about five seconds of detecting a newly saved full checkpoint; this reduces the persistence gap but cannot eliminate loss from abrupt worker termination. The recovery tests simulate interruption and replacement; no new paid preemption test was run. The 33 model and sequence tests plus seven continuation tests passed, and the fingerprinted trainer source is unchanged.

The matched pooled model's two stages are estimated to add about $25, based on a short benchmark. The current planning range for all November usage is $110–125 metered, including existing spending and overhead; pooled runtime remains an estimate. The earlier recipe and cost assumptions are preserved in `runs/v6-audit/cloud-only-20261104/cost-and-pending-pooled.json`.

At 5:46 PM Eastern, after the user approved the $150 cap and checkpoint continuations, `brawl-lab-v6-finish-bounded/finish` replaced the earlier CPU coordinator. The old coordinator was terminated before its replacement was submitted; the existing GPU call continued unchanged. The replacement's configuration and submission are in `runs/v6-audit/cloud-only-20261104/budget150/`. It waits for complete entity stages, then reserves 360–540 minutes for the pooled sequence at a conservative $6/hour, with a separate $2 billing-lag reserve.

If a sequence reaches its time limit with a checkpoint, the coordinator permits at most one additional allocation per architecture, capped at 120 minutes and subject to a fresh budget reservation. It waits for the old call to terminate and release the GPU input before submitting, reloads committed checkpoints, skips completed stages, and retains the original optimizer, learning-rate schedule and data. Ordinary trainer failures, cancellations and uncertain submissions are terminal. The overall coordinator deadline is November 5 at 9:43 AM Eastern. Sixty model, sequence and coordinator tests passed; no live GPU interruption was forced to test this change.

Only cloud training, its CPU coordinator, and its app monitor are active. Steam is closed and must stay closed. The local arena queue and keep-awake process are off. Native W&B runs inside the trainer. Training, stage transitions, bounded checkpoint continuations, and billing checks do not depend on this Mac staying awake. The CPU coordinator checks spending every minute and stops its current GPU call when metered usage plus the $2 margin reaches $145 (approximately $143 reported usage). App-based progress messages may wait while the Mac sleeps. The reserved final evaluation bank remains untouched.

## Historical overnight continuation, November 4

This earlier sequence is terminal: entity pretraining remained partial, teacher fine-tuning never began, and the local queue finished only the three historical v5 checkpoints. The following describes that submitted plan, not the current job.

`experiments/v6_submit.py` submits `train_sequence` with `.spawn()`, records that call ID, and exits. Both training stages execute within one cloud GPU allocation. A separate 90-second CPU probe completed after its submitting process exited, verifying this submission pattern independently of the laptop process. That probe did not test recovery from preemption.

The frozen plan is `runs/v6-audit/overnight-20261104/plan.json`. It resumes entity pretraining from step 37,000 to 119,467, then starts the 43,520-update teacher stage only after pretraining reports completion. Both stages share a 585-minute hard limit. At submission, monthly metered spending was $34.39; a $6/hour reservation for the full limit adds $58.50, leaving margin below the $95 stop threshold and $100 monthly cap. If the deadline arrives before a stage finishes, it saves a partial checkpoint and does not compress its LR schedule or automatically retry.

`experiments/v6_overnight.py` keeps the Mac awake while supervising the job and evaluating models. It checks billing, fetches each completed stage's chosen checkpoint, verifies that every evaluation contains the exact 270 development games, attaches arena results to W&B, and updates a paired comparison. It evaluates historical v5, sft2, att05, entity pretraining, and entity teacher fine-tuning on the same seeds, stages, opponent levels, CPU device, and action sampling settings. The reserved final bank is untouched. A historical comparison is not an isolated test of entity attention; the matched pooled model has not been trained.

Match evaluations require this Mac plugged in with the lid open; the display may sleep. Training submission has no waiting local process. The local queue writes `runs/v6-audit/overnight-20261104/overnight-state.json`, individual evaluation logs, and `comparison.txt`. Its keep-awake assertion ends when the queue exits. It never submits or retries training, and incomplete training phases are not presented as completed model comparisons.

After a local queue interruption, `experiments/v6_overnight.py --plan PATH --resume` continues evaluations, preserving completed games and checking that their schedule and checkpoint have not changed. This flag does not resubmit cloud training. Small files from Modal are downloaded to files before parsing, since the CLI appends progress text when streaming them to stdout.

## Measured speed and cost

The H100 benchmark used the full architecture, BF16, compilation, effective batch 128, micro-batch 32 and 256-tick chunks. Excluding the first compilation/warm-up interval, and including a pool-refresh stall, throughput was approximately 112,481 scored ticks/second for entity attention and 239,653 for the pooled control. Peak allocated GPU memory was 12.25 GB and 3.07 GB. These are short-run measurements; a full teacher stage may have different loading costs.

At the advertised H100 plus 8 CPU cores and 32 GiB rate of $4.582224/hour, the measured rates imply approximately $39 entity pretraining and $18 pooled pretraining. Scaling to the proposed teacher-stage exposure adds approximately $14 and $7 if throughput holds. The combined arithmetic estimate is about $78; allow roughly **$90–110 for the full one-seed pair**, including startup, validation, checkpointing and additional loading variation. Credits and storage are separate. The existing monthly cap still applies. [Modal pricing](https://modal.com/pricing).

Two benchmark runs used about $0.45 of estimated GPU/CPU/RAM compute combined, before image-build overhead. The first measured eager execution; the second established the compiled recipe. Model-only cached inference plus input tensor preparation measured 2.47 ms median and 2.57 ms p95 on this Mac's CPU with two threads. That excludes bridge parsing and game execution.

Local evidence is in `runs/v6-audit/`: `ready.json`, `coverage.json`, `benchmark-corrected.json`, and `live-latency.json`. The corrected benchmark combines equal-target intervals as total targets divided by total time, so loading stalls are included. GPU forward-versus-cache maximum differences were under `8e-6`. The tests also verify the history boundary, object-order invariance, masking, recorded/live input parity, label alignment, exact CPU resume, gradient accumulation and checkpoint deployment.
