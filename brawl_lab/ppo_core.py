"""PPO building blocks for fine-tuning the v5 policy against the built-in bots.

Pure functions and one small module, with no game or file access, so each piece can be
tested on its own:
    - per_tick_rewards: the reward of every action, from the recorded match state,
    - generalized_advantages: GAE advantages and value targets for one match,
    - plan_chunks: how a whole match is cut into model-sized chunks, scoring each tick
      exactly once,
    - clipped_policy_loss, reference_kl, masked_mean: the PPO loss terms,
    - ValueHead: the critic, a small network on the policy's trunk features.

Conventions, as in brawl_lab.train_v5: at tick t the policy chooses the mask held at
t + 1, so the action of tick t is mask[t + 1], and a match of T ticks has T - 1
actions. The reward of action t is what changes between ticks t and t + 1.

Used by brawl_lab.train_ppo; see docs/PPO.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

# A lost life with less own damage than this counts as a self-destruct (falling off the
# stage alone), as in brawl_lab.state_arena.SELF_DESTRUCT_DAMAGE.
SELF_DESTRUCT_DAMAGE = 50.0

# Ticks between the damage reading and the knockout, as brawl_lab.state_arena reads the
# damage 32 ms before a knockout (the damage resets to 0 at the knockout itself).
TICKS_BEFORE_KNOCKOUT = 2


@dataclass(frozen=True)
class RewardWeights:
    """How much each event in a match is worth.

    The defaults follow the proposal's reward, alpha * (damage dealt - damage taken)
    + lives taken - lives lost, plus an extra penalty for self-destructs. A life costs
    about 150-190 damage, so 0.01 per damage point makes a life worth about as much as
    the damage it takes to win it.

    Attributes:
        damage: Reward per damage point dealt, and penalty per point taken.
        life: Reward per opponent life taken, and penalty per own life lost.
        self_destruct: Extra penalty per own life lost with little damage taken.
        win: Reward for winning the match at its last tick, and penalty for losing.
    """

    damage: float = 0.01
    life: float = 1.0
    self_destruct: float = 1.0
    win: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Return the weights as a plain dict, for saving with a checkpoint.

        Returns:
            The weights keyed by field name.
        """
        return asdict(self)


def per_tick_rewards(
    damage: np.ndarray,
    stocks: np.ndarray,
    view: int,
    weights: RewardWeights,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute the reward of every action in one match, for one fighter.

    Args:
        damage: Each fighter's damage per tick, shape (T, 2); NaN while a fighter is
            not on the stage.
        stocks: Each fighter's lives left per tick, shape (T, 2).
        view: The fighter the policy controls (0 or 1).
        weights: How much each event is worth.

    Returns:
        (rewards of shape (T - 1,), totals of each event over the match: "damage_dealt",
        "damage_taken", "lives_taken", "lives_lost", "self_destructs", "won",
        "reward").

    Raises:
        ValueError: If the arrays are not (T, 2) with T >= 2, or view is not 0 or 1.
    """
    if damage.shape != stocks.shape or damage.ndim != 2 or damage.shape[1] != 2:
        raise ValueError(
            f"expected (T, 2) arrays, got {damage.shape} and {stocks.shape}"
        )
    if len(damage) < 2:
        raise ValueError("a match needs at least 2 ticks")
    if view not in (0, 1):
        raise ValueError(f"view must be 0 or 1, got {view}")

    own, opponent = view, 1 - view
    damage = np.nan_to_num(damage.astype(np.float64))
    stocks = np.nan_to_num(stocks.astype(np.float64))

    # Damage only rises when a fighter is hit; it drops to 0 at a knockout, so only
    # positive steps count as damage received.
    received = np.clip(np.diff(damage, axis=0), 0.0, None)
    damage_dealt, damage_taken = received[:, opponent], received[:, own]
    lives_taken = np.clip(-np.diff(stocks[:, opponent]), 0.0, None)
    lives_lost = np.clip(-np.diff(stocks[:, own]), 0.0, None)

    # A life lost at action t shows at tick t + 1; read the damage a little earlier.
    before = np.clip(np.arange(len(lives_lost)) - TICKS_BEFORE_KNOCKOUT + 1, 0, None)
    self_destructs = lives_lost * (damage[before, own] < SELF_DESTRUCT_DAMAGE)

    rewards = (
        weights.damage * (damage_dealt - damage_taken)
        + weights.life * (lives_taken - lives_lost)
        - weights.self_destruct * self_destructs
    )

    # Win or loss, decided by who has lives left at the end.
    won = float(np.sign(stocks[-1, own] - stocks[-1, opponent]))
    rewards[-1] += weights.win * won

    totals = {
        "damage_dealt": float(damage_dealt.sum()),
        "damage_taken": float(damage_taken.sum()),
        "lives_taken": float(lives_taken.sum()),
        "lives_lost": float(lives_lost.sum()),
        "self_destructs": float(self_destructs.sum()),
        "won": won,
        "reward": float(rewards.sum()),
    }
    return rewards, totals


def generalized_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    gae_lambda: float,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and value targets for one match.

    Args:
        rewards: Reward of each action, shape (N,).
        values: The critic's value of the state at each action, shape (N,).
        gamma: Discount per tick; 0.995 looks about 200 ticks (3 s) ahead.
        gae_lambda: GAE smoothing between one-step (0) and full-return (1) estimates.
        last_value: Value of the state after the last action; 0 for a finished match.

    Returns:
        (advantages, value targets), both of shape (N,). Value targets are
        advantages + values.

    Raises:
        ValueError: If rewards and values differ in shape.
    """
    if rewards.shape != values.shape:
        raise ValueError(f"shapes differ: {rewards.shape} and {values.shape}")

    advantages = np.zeros(len(rewards), dtype=np.float64)
    next_value, running = last_value, 0.0
    # Walk backwards: each advantage adds this step's surprise to the discounted next
    # one.
    for t in range(len(rewards) - 1, -1, -1):
        surprise = rewards[t] + gamma * next_value - values[t]
        running = surprise + gamma * gae_lambda * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


@dataclass(frozen=True)
class ChunkPlan:
    """One model-sized piece of a match.

    Attributes:
        match: Index of the match in the iteration's list of matches.
        start: First input tick; the chunk covers ticks [start, start + length).
        score_from: First tick whose action is scored in this chunk.
        score_to: Tick after the last scored one.
    """

    match: int
    start: int
    score_from: int
    score_to: int


def plan_chunks(match: int, actions: int, length: int, burn: int) -> list[ChunkPlan]:
    """Cut one match into fixed-length chunks so every action is scored exactly once.

    The first chunk starts at tick 0 and scores from there, as a live match starts.
    Later chunks start `burn` ticks before their first scored tick, so attention has
    context (as brawl_lab.train_v5 does). The last chunk is moved back to end at the
    last action; ticks an earlier chunk already scored are not scored again.

    Args:
        match: Index of the match.
        actions: Number of actions in the match (ticks - 1).
        length: Ticks per chunk.
        burn: Context-only ticks at the start of every chunk but the first; must be
            smaller than length.

    Returns:
        The match's chunks, in order. Empty when the match is shorter than one chunk.

    Raises:
        ValueError: If burn is not in [0, length).
    """
    if not 0 <= burn < length:
        raise ValueError(
            f"burn must be in [0, length), got burn={burn}, length={length}"
        )
    if actions < length:
        return []

    chunks = [ChunkPlan(match, 0, 0, length)]
    scored_until = length
    while scored_until < actions:
        start = min(scored_until - burn, actions - length)
        chunks.append(ChunkPlan(match, start, scored_until, start + length))
        scored_until = start + length
    return chunks


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average the values where mask is true.

    Args:
        values: Any tensor.
        mask: Boolean tensor of the same shape.

    Returns:
        The mean over the selected entries (0 when none are selected).
    """
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp(min=1.0)


def clipped_policy_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    scored: torch.Tensor,
    clip: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """PPO's clipped surrogate loss (Schulman et al., 2017).

    Each action's probability ratio, new over old, may move the loss only within
    [1 - clip, 1 + clip], so one update cannot change the policy much.

    Args:
        new_logp: Log-probability of each taken action under the policy being trained.
        old_logp: Its log-probability under the policy that played the matches.
        advantages: How much better than expected each action was (normalised).
        scored: Which entries count.
        clip: Clipping range, usually 0.1-0.2.

    Returns:
        (loss to minimise, diagnostics: "clip_fraction" (share of clipped ratios) and
        "approx_kl" (estimate of KL(old || new); a large value means a big step)).
    """
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages
    loss = -masked_mean(torch.minimum(unclipped, clipped), scored)

    with torch.no_grad():
        clip_fraction = masked_mean(((ratio - 1.0).abs() > clip).float(), scored)
        # The "k3" estimator: (ratio - 1) - log ratio, always >= 0.
        approx_kl = masked_mean((ratio - 1.0) - log_ratio, scored)
    return loss, {"clip_fraction": clip_fraction, "approx_kl": approx_kl}


def reference_kl(
    new_logp: torch.Tensor, reference_logp: torch.Tensor, scored: torch.Tensor
) -> torch.Tensor:
    """Estimate KL(policy || reference) from the taken actions (the "k3" estimator).

    This keeps the policy close to the imitation policy it started from, as AlphaStar
    and the proposal do. With r = p_ref(a) / p(a) for an action a sampled from the
    policy, (r - 1) - log r is an unbiased, never-negative estimate of the KL.

    Args:
        new_logp: Log-probability of each taken action under the policy being trained.
        reference_logp: Its log-probability under the reference (imitation) policy.
        scored: Which entries count.

    Returns:
        The estimated KL, a scalar with gradient through new_logp.
    """
    log_ratio = reference_logp - new_logp
    return masked_mean(log_ratio.exp() - 1.0 - log_ratio, scored)


class ValueHead(nn.Module):
    """The critic: estimates the discounted future reward from the trunk's features.

    A small two-layer network on brawl_lab.state_v5.Policy.hidden() features. By default
    the trainer detaches the features, so value training cannot disturb the policy.
    """

    def __init__(self, width: int, hidden: int = 256) -> None:
        """Create the head.

        Args:
            width: Width of the policy's trunk features.
            hidden: Width of the hidden layer.
        """
        super().__init__()
        self.width, self.hidden = width, hidden
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Estimate the value of every tick.

        Args:
            features: Trunk features, shape (B, T, width).

        Returns:
            Values, shape (B, T).
        """
        return self.net(features).squeeze(-1)

    def config(self) -> dict[str, int]:
        """Return the constructor arguments, for saving with a checkpoint.

        Returns:
            {"width": ..., "hidden": ...}.
        """
        return {"width": self.width, "hidden": self.hidden}


def explained_variance(predicted: np.ndarray, target: np.ndarray) -> float:
    """Share of the targets' variance the critic explains (1 is perfect, 0 is useless).

    Args:
        predicted: The critic's values.
        target: The value targets.

    Returns:
        1 - Var(target - predicted) / Var(target), or NaN when the targets are constant.
    """
    variance = float(np.var(target))
    if variance == 0.0:
        return float("nan")
    return 1.0 - float(np.var(target - predicted)) / variance
