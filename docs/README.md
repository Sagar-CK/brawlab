# Documentation

Start with the [repository README](../README.md). The current work is the structured-state action-policy study; older experiments remain useful implementation history.

## Current study

| Document | Use |
| --- | --- |
| [Roadmap](ROADMAP.md) | Stage order, current blockers, and the test for moving on. |
| [Research protocol](RESEARCH_PLAN.md) | Data, controls, compute, evaluation, and uncertainty. |
| [Size pilot](size-pilot-20261115.md) | Completed training, fixed endpoints, and paused live comparison. |
| [Figure plan](FIGURES.md) | Measured curves, synthetic examples, and required data. |
| [Rohith's branches](BRANCH_REVIEW.md) | Reviewed commits, test results, and integration requirements. |

The roadmap owns stage numbering. The protocol owns comparison rules. Each dated run note records what happened in that study. The README summarizes them; local `runs/` files contain the detailed execution evidence.

## Technical references

| Document | Scope |
| --- | --- |
| [Game state](GAME_STATE.md) | Recorder, policy, and arena development history. |
| [v6 implementation](v6-training.md) | Entity/pooled architecture and the November 3–5 training recipe. Its launch history is historical. |
| [RL design](rl-design.md) | November 7 reward and PPO proposal; reconcile with the branch review before implementation. |
| [Vocabulary](CONTEXT.md) | Observation, policy, action, reward, and timing terms. |
| [Data sources](DATA_SOURCES.md) | Source exploration and reconstruction limits. |
| [Local verification](LOCAL_VERIFICATION.md) | Earlier local setup and verification notes. |

## Historical and publication material

- [October roadmap](archive/roadmap-20261025.md): original imitation, DAgger, RL, and world-model sequence, including dated results and cost estimates.
- [Earlier research plan](archive/research-plan-20261109.md): original imagination proposal and the November 9 comparison protocol.
- [Early training workflow](TRAINING.md), [local results](LOCAL_RESULTS.md), and [Brawlgym comparison](BRAWLGYM_COMPARISON.md): earlier replay/pixel work.
- [Report PDF](report/report.pdf), [LaTeX source](report/report.tex), and [Overleaf project](https://www.overleaf.com/project/6af938b3dc4c574be12543ca): November 16 pilot measurements, current execution status, and the action-policy study plan. The [figure appendix](report/figure-plan.tex) contains explicitly synthetic examples. See [report build instructions](report/README.md).
- [Training history](history/training-history.tex): detailed historical narrative.

Historical commands, spending estimates, and statements that a job is running are dated records, not instructions to restart those jobs.
