# Rohith's branches

Reviewed November 16, 2026 after fetching `origin`. Both branches are based on committed `main` at `856e9ed`; the current working directory also contains uncommitted v6, RL, and evaluation changes. Neither branch was merged or checked out over that work.

## Evaluation statistics

Branch: [`eval-stats`](https://github.com/Sagar-CK/brawlab/tree/a9a73b421b278f555d6464384296f7b55ee469be). Rohith authored six commits on November 15; head `a9a73b421b278f555d6464384296f7b55ee469be`. The branch adds 11 files, including tests.

| File | Contribution |
| --- | --- |
| `analysis/arena_eval_utils.py` | Shared report loading, opponent groups, metrics, and output helpers. |
| `analysis/win_rate_ranges.py` | Wilson intervals for a model's binary win rate. |
| `analysis/paired_model_gaps.py` | Paired bootstrap differences and a McNemar test on binary wins. |
| `analysis/power_analysis.py` | Simulated sample-size requirements under declared win rates, gaps, and correlation. |
| `analysis/multi_run_comparison.py` | Two-level resampling over evaluation matches and independently resampled training runs. |
| `tests/analysis/` | Tests for loaders, metrics, pairing, uncertainty, and sample-size simulation. |

These are useful foundations for confirmation studies. Before using them for the current bank:

1. **Keep both slots.** The loader keys matches by `(seed, level)` and keeps the last duplicate. Our two slots share those values, so one would overwrite the other. Use `(setup_id, policy_slot)` within each arm/run, reject duplicate keys, and verify every key against the expected bank.
2. **Use the declared score.** The current `win_rate` metric maps only `outcome == "win"` to one, so draws become zero. Add mean points with draws worth 0.5, explicit wins/draws/losses, and stock measures. A Wilson interval for binary wins does not directly describe this point score.
3. **Require the full bank.** `shared_match_keys` intersects available games. Our study requires all 700 entries per arm, including both slots, before reporting the final comparison. Do not silently analyze whichever games survived.
4. **Resample whole setups.** Retain both slots, stratify by opponent level, and share setup draws across arms. For multiple training seeds, declare whether seed pairings are meaningful; the branch currently resamples each model's runs independently.
5. **Show the full ladder.** Default level names cover Hard, Extreme, and Chosen. Add Dummy, Weak, Easy, and Medium while keeping the equal mean over the top three as the primary metric.
6. **Respect what intervals establish.** A range excluding zero is evidence under the chosen sampling assumptions, not proof that an improvement is stable. Keep the one-training-seed limitation, multiple-comparison rule, and practical effect threshold visible. Use power simulations to plan future banks, not to alter the frozen pilot after seeing outcomes.

The relevant source is the [shared loader](https://github.com/Sagar-CK/brawlab/blob/a9a73b421b278f555d6464384296f7b55ee469be/analysis/arena_eval_utils.py) and [multi-run comparison](https://github.com/Sagar-CK/brawlab/blob/a9a73b421b278f555d6464384296f7b55ee469be/analysis/multi_run_comparison.py). The current finite worker's aggregation contract stays authoritative for the frozen size pilot.

## PPO fine-tuning

Branch: [`ppo-finetune`](https://github.com/Sagar-CK/brawlab/tree/5864108cef113acb60dfb698fde298f7051930b2). Rohith authored its single commit on November 15; head `5864108cef113acb60dfb698fde298f7051930b2`. It changes nine files.

| File | Contribution |
| --- | --- |
| `brawl_lab/ppo_core.py` | Rewards from damage/stocks, advantage estimates, PPO/KL loss terms, chunking, and a value head. |
| `brawl_lab/state_ppo_data.py` | Convert arena rollouts to update data. |
| `brawl_lab/train_ppo.py` | Critic warmup, behavior-probability checks, clipped PPO updates, and playable v5 checkpoints. |
| `brawl_lab/state_play.py` | Log the sampled action's log-probability on the v5 path. |
| `brawl_lab/state_v5.py` | Expose hidden features for the critic while preserving the action-head forward path. |
| `experiments/ppo-loop.sh` | Finite play, convert, update loop with checkpoint-based continuation. |
| `docs/PPO.md`, `tests/ppo/` | Usage, assumptions, and tests on small synthetic matches/models. |

The behavior-probability check and isolated PPO primitives are particularly useful. Integration needs a decision between this path and the local `train_rl.py` / `rl_data.py` / `experiments/rl.py` path, which already covers value fitting, advantage-weighted regression, and PPO. Keep one supported runner after reconciling them.

Before a new RL pilot:

- Adapt the critic/checkpoint and action-probability logging to the selected policy family. Rohith's branch targets v5; our current size study uses v6.
- Resolve the overlapping `state_play.py` and `state_v5.py` changes explicitly. Do not replace the frozen comparison's source files while it is unfinished.
- Choose one reward contract. The branch defaults to damage weight 0.01, self-destruct penalty 1, and discount 0.995; the earlier local RL design proposed 0.005, 0.5, and 0.999. Those are different experiments.
- Verify reward/action alignment, terminal and capped-match handling, finite-history recomputation, initial PPO ratios, and sampled-action probability agreement on the selected deployment path.
- Replace seed-range conventions with exact exclusion checks against the evaluation banks. Preserve policy hashes and opponent identity in rollout manifests.
- Add the current resource, exclusive-lock, and failure-stop controls to the chosen orchestration path. The branch loop defaults to four A instances and MPS and must not serve as the current one-E1 comparison runner.
- Review optimizer continuity and the sampled-action KL estimate. The branch starts a fresh optimizer each iteration and documents that its KL estimate is not a sum over all 1,024 actions.

See the branch's [PPO documentation](https://github.com/Sagar-CK/brawlab/blob/5864108cef113acb60dfb698fde298f7051930b2/docs/PPO.md). Its commands are not a request to launch training or games.

## Checks performed

Each fetched commit was exported to a separate temporary directory and tested with the repository's virtual environment, using one CPU thread. The working directory's source files were not replaced.

| Branch | Command in exported source | Result |
| --- | --- | --- |
| `eval-stats` | `PYTHONPATH=. python -m pytest tests/analysis -q` | 46 passed. |
| `ppo-finetune` | `PYTHONPATH=. python -m pytest tests/ppo -q` | 23 passed. |

These are code-level checks on synthetic data. No GPU training allocation or live game was started, and the tests do not establish policy quality or compatibility with the new 700-entry bank.

## Suggested integration order

1. Adapt and test the analysis code against complete mirrored development banks, including duplicate, draw, missing-slot, and setup-resampling cases.
2. Compare its outputs against the finite worker on the same validated records without changing the frozen pilot's result definition.
3. Reconcile the two RL implementations, then verify a single supported v6-compatible path before proposing a fresh, separately budgeted PPO pilot.

Repository cleanup here means clear entry points and retained history. No experimental code, run evidence, or local modifications were discarded, and neither branch was merged.
