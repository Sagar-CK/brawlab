# Action-policy roadmap

The [project README](../README.md) is the current experiment record. It contains the November 24 width decision, measured graphs, and the training and evaluation rules for new runs. This document preserves the earlier study design.

Updated November 16, 2026. This is the order of the current structured-state study. [The protocol](RESEARCH_PLAN.md) defines fair comparisons; [the pilot record](size-pilot-20261115.md) records execution. The [October roadmap](archive/roadmap-20261025.md) retains earlier experiments, estimates, and results.

## Current position

The three-width training pilot is complete. Offline learning curves are measured. Live evaluation is paused at 802/2,800 validated games, with a recorded/live input mismatch in width-256 batch 0046 awaiting investigation. The Chosen reference has all 700 fixed entries. The worker, autoplay, and scheduled monitor are off at the user's request.

The immediate work is to explain that mismatch from retained evidence, repair and verify the affected path if needed, and resume only when requested. Preserve completed entries, raw attempts, checkpoints, and frozen schedules. The comparison is unfinished until every arm has exactly the same 700 valid `(setup_id, policy_slot)` pairs.

## Study stages

| # | Stage | What changes | Move on when | Status |
| --- | --- | --- | --- | --- |
| 1 | Network size | Temporal widths 256, 384, 512; same pooled encoder, eight layers, 64-tick history, data, and plain imitation objective. | Full development comparison passes all checks; report offline learning, live scores, and inference cost separately. Use the pilot to propose common budgets and an equal tuning allowance for multi-seed confirmation. | Training and offline curves complete; live comparison paused. |
| 2 | History | 32, 64, 128, 256 ticks at the chosen width. | Common scored timestamps and context masks are verified; compare exposure and allocation-time curves. Include a two-width, two-history check before attributing a result solely to history. | Planned. |
| 3 | Policy design | Pooling versus entity attention, rotary versus learned positions, independent versus autoregressive action heads, one factor at a time. | Each paired comparison uses the frozen size/history reference and the same observations. Any combined design has its own evaluation. | Planned; v6 entity and pooled implementations already exist. |
| 4 | Input groups | Remove one group from the selected full-state model: fighter/combat state, identities and attributes, geometry, objects, or timers. | Retrain each control on the same examples and targets; report both prediction and live-play changes. | Planned. |
| 5 | Offline objective | Plain versus return-weighted behavior cloning, which gives more weight to actions in successful trajectories. | Reward and weighting rules are frozen; both arms see identical examples and exposure, with cost reported separately. | Planned. |
| 6 | RL against bots | PPO updates from newly collected games, starting from the selected imitation policy. | Fresh rollout seeds exclude evaluation banks; checkpoint identity, action log-probabilities, history, and reward timing pass checks. Show live score versus real-game steps and training cost. | Local RL code and Rohith's PPO branch need integration review. |
| 7 | Opponent generalization | A fixed evaluation opponent set; later, a training league of past policies. | The opponent set is kept out of training, and gains persist beyond the bot matchups used to tune the agent. | Later; no run budget selected. |

DAgger, querying expert controls on states the learner visits, is a possible additional comparison after the imitation baseline. It requires new expert labels and a control with the same additional label budget. Return conditioning is also separate from return weighting. Neither is silently added to the size or history experiments.

## Data work attached to the stages

| Change | Existing recordings support | Derive or repack | New logging or collection |
| --- | --- | --- | --- |
| Width, history, position encoding, action heads | State sequences and applied controls from the common audited pool. | History windows, future-control labels, and common valid target masks. | Only if the chosen history or labels are missing from the original record. |
| Entity encoding and input removals | The same recorded fighters and object slots used by the full-state control. | Object sets, verified game-table joins, and field masks. | Recorder overflow or absent combat/object fields requires revised logging and a common replacement dataset. |
| Return-weighted imitation | Complete state sequences with damage, stocks, and terminal outcomes. | Rewards, discounted returns, and frozen example weights. | Missing outcomes cannot be recovered by inventing labels; recollect where necessary. |
| DAgger | The deployed policy and expert-query path. | Convert newly labelled learner states into the common input format. | Expert controls on newly visited states. |
| PPO and self-play | Policy architecture, arena, and raw state/action logs. | Reward calculations and training chunks. | Fresh on-policy trajectories, exact sampled-action log-probabilities, policy hashes, and opponent identity. |

## Evaluation and branch integration

Report Dummy, Weak, Easy, Medium, Hard, Extreme, and Chosen separately. Primary mean points use Hard, Extreme, and Chosen with draws worth half. Keep both fighter slots together when resampling setups. A single trained seed supports only conditional uncertainty; confirm selected comparisons with multiple seeds and a declared total budget.

Rohith's `eval-stats` branch is the first integration candidate after adapting it to complete mirrored banks. Reconcile `ppo-finetune` with `train_rl.py` before establishing one supported RL entry point. The [branch review](BRANCH_REVIEW.md) records compatibility gaps and the tests already run. These integrations must preserve the frozen pilot's sources or occur in a separate versioned study after its comparison is resolved.

## Later extensions

A world model predicts what follows an action. It may eventually support predictive auxiliary training, imagined policy updates, or live planning, but those are separate future studies. Establish the direct action policy and its evaluation first. Human demonstrations and pixels similarly require their own data contracts and comparisons.

## Execution boundaries

The game runs in private local copies on the Mac. The paused size comparison uses one E1 instance, one inference CPU thread, and its finite worker. Normal or warning memory pressure is permitted with at least 20% free memory and 25 GiB free disk. Resume requires the user's request; no new training allocation, automatic retry, or old evaluation queue is implied by this roadmap.

The final bank remains sealed. Future studies must freeze configurations, seeds, budgets, stopping rules, and analysis before execution. Historical estimates and synthetic figure examples do not authorize runs or establish results.
