# Action-policy research protocol

The [project README](../README.md) is the current experiment record. It contains the November 24 width decision, measured graphs, and the training and evaluation rules for new runs. This document preserves the earlier study design.

Updated November 16, 2026. The question is how model size, recent history, policy design, and training objectives affect autonomous Brawlhalla play under a declared resource budget. The [roadmap](ROADMAP.md) gives the execution order. Earlier world-model proposals and the November 9 protocol are retained in the [archive](archive/research-plan-20261109.md).

## Reference policy and data

Start with the pooled v6 family: eight transformer layers, eight attention heads, four independent future-control heads, and a 64-tick total history. Live play samples only the next-tick head at temperature 1 and acts every 16 ms. Later tests change history, encoding, position representation, or action heads separately.

The size pilot freezes 32,417 training, 1,834 validation, and 1,756 test matches. Only Chosen-controlled perspectives supply expert targets. Both fighter perspectives and duplicate setups stay in the same split. Data hashes, excluded recordings, game-table hashes, target masks, and the source mixture belong to the run specification. The current dataset has no Chosen-versus-Dummy demonstrations; Dummy evaluation is a functionality diagnostic.

Existing recordings support size and architecture tests, history windows, future-control labels, and input removals. Verified tables supply geometry and legend attributes. Return labels can be derived from complete damage, stock, and outcome sequences. Missing combat state, missing terminal outcomes, or recorder overflow requires new logging or collection. Any revised dataset is shared by all arms of a new named comparison; the completed pilot remains frozen.

## Questions and controls

| Factor | Comparison | Controls |
| --- | --- | --- |
| Size | Widths 256, 384, 512. | Same depth, encoder, history, observations, targets, batch construction, and optimizer recipe. Width and parameter count are the intended changes. |
| History | 32, 64, 128, 256 ticks. | Chosen width, common target timestamps, sufficient context, and identical future-label masks. Specify the total receptive field. |
| Entity encoding | Pooled sets versus entity attention. | Same factual inputs, temporal model, and history. Report useful parameter counts and cost. |
| Position encoding | Rotary versus learned positions. | Same history, width, training data, and deployment cache behavior. |
| Action head | Independent versus autoregressive future-control predictions. | Same prediction offsets and execution cadence; separately verify teacher forcing and live sampling. |
| Inputs | Full state versus one removed field group. | Same architecture, retraining recipe, examples, and target timestamps. Preserve original recordings. |
| Offline objective | Plain versus return-weighted behavior cloning. | Same examples and exposure; frozen reward, return horizon, and weighting rule. Pair the initial checkpoint if using a continuation stage. |
| Online improvement | PPO from the selected imitation policy. | Fresh on-policy collection, fixed opponent schedule distribution and reward, declared real-game-step and compute budgets. |

Choose a reference after each stage and freeze it before the next. A sequence of separate gains does not establish their combined effect. Evaluate combinations explicitly, and use a two-by-two design when claiming an interaction. DAgger and return conditioning remain optional additional factors.

## Compute, exposure, and model selection

Show learning against both elapsed allocation-hours and supervised tick presentations. One presentation is one expert decision timestamp with its available future-control labels; repeated presentations count again. Context-only ticks and the four output heads do not create extra examples. Report unique data separately.

Allocation-hours include loading, compilation, validation, saving, and optimization on the stated hardware. They measure operational cost, not hardware-independent FLOPs. If a later study claims equal arithmetic compute, profile the full forward/backward and auxiliary work explicitly. Equal exposure, equal time, and equal parameter counts are different controls.

The completed pilot uses one training seed per width, up to two H100 allocation-hours each, 100 warmup updates, then a constant learning rate. Its live comparison uses the immutable final time-budget checkpoints: steps 45,802, 46,287, and 47,297 for widths 256, 384, and 512. No checkpoint or game is selected using observed live outcomes. This pilot estimates feasibility and cost; it cannot establish convergence or a robust best width.

Before confirmation, declare common compute limits, checkpoint positions, an equal tuning allowance, at least three training seeds, and the full cost including failed runs and evaluation. Select settings on development results only. Pair initialization and data-order seeds where meaningful, show every seed, and retain the budget endpoint even if a separately predeclared selection rule chooses an earlier checkpoint. Extensions require a new declared budget for the comparison family.

## Live evaluation

Every arm plays the same fixed DEVELOPMENT bank: 50 setups at each of seven opponent levels, both fighter slots, for 700 games. A setup specifies its seed, legends, stage, opponent level, and rules. The Chosen bot supplies a reference on the same entries. The size comparison has four arms and 2,800 required valid games; its first balanced 14 entries per arm remain in those totals.

The primary score is the equal mean of points against Hard, Extreme, and Chosen: win = 1, draw = 0.5, loss = 0. Show all seven levels, including Easy and Dummy, with wins/draws/losses, stocks taken and lost, and stock margin. Add damage, recovery behavior, and decision latency where measured. Label low-damage KOs as a self-destruct proxy until checked against gameplay.

Validate fixed setups, both slots, 16 ms action timing, sampling seeds, checkpoint identity, recorded/live input agreement, and complete 480,000 ms capped matches. A cap can supply a live outcome under the frozen rule; diagnostic conversion of that recording supplies no winner training label. Invalid or interrupted attempts remain in the evidence and outside the valid denominator.

Ordinary errors stop the current worker for review. Resource pauses preserve completed games and unfinished entries. Do not replace the bank with the intersection of successful games, start an unlimited retry queue, or change match selection after seeing outcomes. Aggregate the size comparison once all four arms have exactly the same 700 valid `(setup_id, policy_slot)` keys and their hashes verify.

## Uncertainty and claims

Resample setup IDs within opponent levels, retaining both fighter slots and using the same sampled setups across arms. Report paired differences and uncertainty for the primary score as well as per-level results. For this one-seed pilot, the intervals are conditional on the trained checkpoints and do not measure variation from retraining.

Confirmation comparisons also resample training runs. Declare whether training seeds are paired across models; keep paired seeds together where the design pairs them. Three seeds still provide limited precision. An interval spanning both a useful gain and a useful loss is inconclusive. Fix the smallest useful improvement and comparison family before confirmation, and account for multiple comparisons when making several claims.

Rohith's statistical branch supplies useful building blocks, but its legacy keys, binary win metric, and shared-subset analysis require adaptation to this contract. See [the review](BRANCH_REVIEW.md). Sample-size simulations inform future study design, not changes to an evaluation bank after results are observed.

## Policy improvement after imitation

Return-weighted behavior cloning is an offline comparison on the same examples. It differs from return conditioning, where a requested future return becomes an input. Both need explicit reward definitions; neither belongs in the plain-imitation size pilot.

PPO updates a policy from fresh games it played itself. Record the exact sampled actions, their probabilities, the behavior checkpoint hash, opponent identity, and the observation history. Verify those probabilities against the training path before the first update. Freeze reward timing, value targets, and terminal/truncation handling. Historical trajectories from another policy are not ordinary on-policy PPO data.

Plot improvement against newly collected real-game steps and report update cost separately. The frozen imitation start shows improvement over initialization; it is not a compute-matched learning control. Revisiting history during RL requires each history's own imitation baseline. Self-play needs a separate evaluation opponent bank excluded from training.

## Figures and scope

The [figure plan](FIGURES.md) distinguishes measured offline curves from pending live charts. Empty chart slots name the axes and comparison without invented data. Compute/exposure curves stay separate from live results, and neither validation loss nor example videos replace the full game denominator.

World-model prediction, imagined rollouts, pixels, and human-data mixtures are later extensions with their own controls. The present study establishes the direct action policy first. The final evaluation bank remains sealed until finalists, checkpoints, and analysis are fixed; this documentation update does not open it or authorize new jobs.
