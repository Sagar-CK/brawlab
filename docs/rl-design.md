# RL against the bots: design

> Historical November 7 proposal. The current [roadmap](ROADMAP.md) places PPO after the controlled imitation-policy studies. [Rohith's branch review](BRANCH_REVIEW.md) records implementation overlap and differing reward defaults that need reconciliation before a new RL run.

November 7, 2026. This was step 5 of the [October roadmap](archive/roadmap-20261025.md). The goal had two stages: match the Chosen bot's own match statistics against every evaluated bot level, then go past it through self-play. The results, proposed reward, and cost estimates below belong to that earlier design.

## Why RL, and where we start

Imitation has stopped improving wins. More teacher data kept lowering held-out loss up to 22,754 matches (sft3), but wins stayed flat after about 16,000. DAgger, a 90M model, loss reweighting and the v6 entity model did not close the gap either. The model copies how often the Chosen bot attacks but not when. Imitation-only models were hit first within 500 ms after 23% of their attack presses, against the teacher's 16%, and landed first after 27% against 37%. The only change that raised wins was the attack-outcome fine-tune (att05), and it is already a one-step policy gradient: it raises the probability of attack presses that landed first within 500 ms and lowers the ones that got punished. It brought the hit-first share to the teacher's 16%, but lands first only about 30% of the time.

The **parity target** is the Chosen bot playing the same opponents. These are its numbers from the teacher collections (about 4,500 matches each in control-5k to control-8k), next to the best model on the 270-match development bank:

| Against | Chosen bot wins | Chosen bot damage dealt / taken per match | sft2-att05 wins |
|---|---|---|---|
| Hard | 72–76% | 542–554 / 414–417 | 29% (26 of 90) |
| Extreme | 64–65% | 528–534 / 449–451 | 27% (24 of 90) |
| Chosen | 48–50% | 484–492 / 489–492 | 11% (10 of 90) |

Over Hard and above, sft2-att05 deals 407 damage and takes 539 per match, takes 1.71 stocks and loses 2.72, and self-destructs 0.14 times. The first milestone below replaces the teacher-collection numbers with the Chosen bot playing exactly the 270 development setups, so every comparison is paired.

The starting policy is v5 `sft2-att05` (`runs/modal/v5-512x8-r14-sft2-att05/ckpt-002000.pt`): its live inference path is proven, it remembers about 16 s, and it has the best wins. The v6 results (pooled control and att05 on both v6 models, `experiments/results/v6-att05-compare.txt`) can change this choice. Nothing below depends on the architecture except the value head.

## The loop

This is PPO with a KL penalty, the same setup as RLHF for language models. The **policy** π_θ(a_t | s_t) is the current model. The state s_t is the game state the model already reads, with its history. The action a_t is one of the 1,024 button combinations, chosen every 16 ms tick from the first of the model's four prediction heads. The **reference policy** π_ref is a frozen copy of the starting model, playing the role the SFT model plays in RLHF.

Each round:

1. The Mac plays N matches with the current checkpoint against Hard, Extreme and Chosen bots, on fresh game seeds (never from the development or final banks), sampling at temperature 1. For every tick it logs the action taken and its log-probability under the policy that played it.
2. The matches go to the Modal volume. On an H100 we compute rewards, run the value head, compute advantages, and take a few epochs of PPO updates.
3. The new checkpoint comes back to the Mac and the next round starts.

The rollout win rate of each round is a free running metric, since those seeds are new. The development bank is played every few rounds, the final bank once at the end.

### Reward

Every quantity comes from the recorded state:

r_t = 0.005 · (damage dealt_t − damage taken_t) + (stocks taken_t − stocks lost_t) − 0.5 · (self-destruct_t)

Damage counts only positive steps, since damage resets to 0 at a KO. At 0.005 per point, the 190 damage at which bots are typically KO'd is worth about one stock, so damage gives a dense signal inside each exchange and stocks decide the sign over a whole match. A self-destruct is a lost stock below 50 damage (`state_arena.SELF_DESTRUCT_DAMAGE`); the extra penalty targets the recovery failures in the demo videos, which att05 made more frequent (0.08 to 0.11–0.13 per match on every base).

There is no separate win bonus at first: the match is decided by stocks, which the reward already counts. If the policy learns to stall, a small per-tick time cost is the first fix.

### Advantage and value

A **value head** V(s_t) is a new linear output on the model's last hidden state, predicting the discounted return from tick t. The advantage A_t, how much better the actual outcome was than the value head expected, is computed with GAE over ticks.

Starting values: γ = 0.999 per tick, a half-life of about 11 s, which covers an exchange and most of a stock; λ = 0.95. An untrained value head makes the first PPO updates noise, so it is trained first with the policy frozen (milestone 1 below).

### Objective

Per update:

L(θ) = −E_t[min(ρ_t A_t, clip(ρ_t, 1 − ε, 1 + ε) A_t)] + c_v · E_t[(V_θ(s_t) − R_t)²] + β · E_t[KL(π_θ(· | s_t) ‖ π_ref(· | s_t))] + λ_BC · L_teacher

- ρ_t = π_θ(a_t | s_t) / π_old(a_t | s_t) is the probability ratio between the model being trained and the one that played. Clipping at ε (start at 0.2) stops one batch from moving the policy far.
- The KL term keeps the policy close to the starting model. Round 8 showed what happens without an anchor: relabelling punished presses to "keep holding" made the model passive, and it fell to 3% wins. β is tuned by watching input changes per second and attack presses per minute against the starting model's values (about 8 and 36).
- L_teacher is the ordinary imitation loss on teacher chunks, mixed in as the SFT recipe already mixes 25% teacher data (the "PPO-ptx" term from InstructGPT). It keeps skills the rollouts rarely exercise, such as weapon pick-ups and rare recoveries, from decaying. An option is to label states the policy itself reaches with the Chosen bot's choices (the `--expert` mode from DAgger) and use those instead. That puts the anchor on the policy's own states, but costs arena time we haven't measured.

About 87% of ticks repeat the previous action, for the bots in held-out matches and for the policy (about 8 input changes per second at 62.5 ticks per second). Unlike round 8's relabelling, PPO never puts a target on "keep holding", but the per-tick advantages on repeat ticks are where most of the variance will be. If updates are noisy, the first change is to score only ticks where the sampled action differs from the held one, plus a sample of the rest.

Training runs on sequence chunks as SFT does (v5: 384 scored ticks after burn-in), so the model sees the same history it had live.

### Round size and cost

Match play is the bottleneck. With the model choosing every tick, each game copy runs at about 3.2× real time: the last evaluation played 270 matches in 1.7 h on 3 copies (159 per hour; the policy step takes a median 3.9 ms). Without the model, bot-only collection reaches about 1,400 matches per hour on 6 copies.

| Setting | Matches per hour | 300-match round |
|---|---|---|
| 3 copies, laptop in use | about 160 | about 1.9 h |
| 6 copies, overnight | about 320 (estimate) | about 1 h |

A 300-match round is about 3.3M decisions, enough for a large-batch PPO update. GPU time per round should be a few minutes; with container start, upload and download, a round costs well under $1 on Modal, so 30 rounds is roughly $10–20. The laptop's time is the real budget: an overnight run is about 8–10 rounds.

Two changes would raise throughput and should be measured before the long runs:

- A shared policy server that batches all copies' requests. Measured on Oct 31, one model step costs 4.2 ms at batch 1 and 6.6 ms at batch 6 (1.1 ms per game); feature building then becomes the serial part.
- Committing to the model's 4-tick plan for 2 ticks (`state_play --commit 2`), which halves model calls. It changes behavior, so it needs its own evaluation before training with it.

## Data: what exists, what can be derived, what needs new logging

| Need | Status |
|---|---|
| Teacher matches for L_teacher | Exist: 22,754 converted (sft3). Another 5,073 from control-7k/8k are recorded but not converted. |
| The policy's own matches, for the value head and the offline milestone | Exist: 7,835 arena matches with `.policy.npz` logs (5,791 from v5 models), including outcome-1k (1,560) and outcome-2k (900). |
| Rewards, returns, self-destruct flags | Derived from recorded state (damage, stocks, KO times) when the data is loaded, as `state_outcome` derives attack labels; no repacking. |
| Log-probability of the action taken | **New logging.** `.policy.npz` keeps the sampled mask and the top-5 probabilities, so the log-probability is missing whenever the sampled action is outside the top 5. Add one float per tick in `state_play`. Recomputing it on the GPU from the recorded state is the fallback, but needs a live-versus-recomputed parity check (CPU float32 with a cache against GPU bf16). |
| Which checkpoint played each match | **New logging:** the checkpoint hash in the match metadata and the round manifest. |
| Fresh training seeds | **New:** a schedule generator that excludes the development and final banks. outcome-1k already contains 90 development-bank setups (sft2-att05 trained on them too, so earlier comparisons are like-for-like); RL data must not add more. |
| Chosen-bot reference on the development bank | **New collection:** `state_arena --reference --as-level 8` on `experiments/v6-eval-development.json`. Bot-only, so about 20 minutes. |
| Value head in the checkpoint | **Code change:** the v5 model gets the head, and the arena loader must accept and ignore it. |

## Milestones

| # | Step | Where and cost | Move on when |
|---|---|---|---|
| 0 | Chosen-bot reference on the 270 development setups; the parity scorecard (wins, damage, stocks, self-destructs, attack outcomes per level) | Mac, about 20 min | The scorecard exists, with sft2-att05 paired against it |
| 1 | Value head trained on the existing policy and teacher matches with the policy frozen; then an advantage-weighted fine-tune from sft2-att05 (AWR: imitate the policy's own actions, each weighted by exp(A_t / temperature)), the multi-second version of att05 | Modal, about $5; Mac, one 1.7 h evaluation | The value head predicts held-out returns better than a per-level mean, and the fine-tune matches or beats sft2-att05 on wins with fewer self-destructs (paired, 270 matches). If not, the reward or value design is wrong, and it's cheaper to find out here than in the loop. |
| 2 | Logging changes, round pipeline, one-night PPO pilot: 8–10 rounds of 300 matches | Mac overnight; Modal about $5–10 | Rollout win rate rises across rounds, and the final checkpoint beats its start on the development bank (paired difference more than 2 se). Also check rendered matches for degenerate habits. |
| 3 | Scale rounds, with opponent levels weighted toward the ones furthest from parity | Several nights; Modal about $10–20 per night | Within 5 points of the Chosen bot's win rate at each level, and within one standard error on damage and stock margins. Confirmed once on the final bank. |
| 4 | Self-play with a league of past checkpoints, bots still in the mix (roadmap step 6) | Weeks | Beats the Chosen bot reliably. Designed after milestone 3 |

## Risks

- **Collapse to passivity or jitter.** Round 8 became passive; DAgger models changed inputs 12 times per second. The KL term and the teacher loss are the guard. Every round we log input changes per second, attack presses per minute and no-input share, and stop the run if they drift far from the starting model's values.
- **Exploiting bot habits.** The bots are deterministic for a given game seed and have fixed behavior, so RL may find patterns that beat them without being good play. Fresh seeds and a mix of levels reduce this. Renders of a few matches per round (copy V1, `runs/review/`) are the check.
- **Slow progress.** At about 320 matches per hour, PPO may need more rounds than a few nights allow. The batched server and the 2-tick commit are the levers; milestone 1 is the cheaper test of whether the reward and value head carry a useful signal at all.
- **Evaluation noise.** A 90-match schedule swings by about 10 points, so every decision uses all 270 development matches with paired differences and standard errors.
