"""Tests for brawl_lab/ppo_core.py: rewards, advantages, chunking and loss terms."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from brawl_lab.ppo_core import (
    RewardWeights,
    ValueHead,
    clipped_policy_loss,
    explained_variance,
    generalized_advantages,
    masked_mean,
    per_tick_rewards,
    plan_chunks,
    reference_kl,
)


def fight(ticks: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Build a short fight between fighter 0 (the policy) and fighter 1.

    Fighter 1 takes 10 then 20 damage; fighter 0 takes 80 damage and is knocked out,
    then falls off with
    only 5 damage on a fresh life (a self-destruct). Nobody else loses a life.

    Args:
        ticks: Number of ticks (at least 10).

    Returns:
        (damage, stocks), both of shape (ticks, 2).
    """
    damage = np.zeros((ticks, 2))
    stocks = np.full((ticks, 2), 3.0)
    damage[2:, 1] = 10.0  # fighter 1 hit at tick 2
    damage[4:, 1] = 30.0  # and again at tick 4
    damage[3:6, 0] = 80.0  # fighter 0 hit at tick 3, knocked out at tick 6
    damage[6:, 0] = 0.0
    stocks[6:, 0] = 2.0
    damage[7:, 0] = 5.0  # a small hit on the new life
    damage[9:, 0] = np.nan  # falls off at tick 9: not on the stage
    stocks[9:, 0] = 1.0
    return damage, stocks


def test_per_tick_rewards_events() -> None:
    """Each event lands on the action before it shows, with the right weight."""
    damage, stocks = fight()
    weights = RewardWeights(damage=0.01, life=1.0, self_destruct=0.5, win=0.0)
    rewards, totals = per_tick_rewards(damage, stocks, 0, weights)

    assert rewards.shape == (9,)
    assert rewards[1] == pytest.approx(0.1)  # 10 damage dealt (tick 1 -> 2)
    assert rewards[3] == pytest.approx(0.2)  # 20 damage dealt (tick 3 -> 4)
    assert rewards[2] == pytest.approx(-0.8)  # 80 damage taken (tick 2 -> 3)
    assert rewards[5] == pytest.approx(
        -1.0
    )  # life lost with 80 damage: not a self-destruct
    assert rewards[8] == pytest.approx(-1.5)  # life lost with 5 damage: a self-destruct
    assert totals["damage_dealt"] == pytest.approx(30.0)
    assert totals["damage_taken"] == pytest.approx(85.0)
    assert totals["lives_lost"] == 2.0 and totals["self_destructs"] == 1.0
    assert totals["reward"] == pytest.approx(rewards.sum())


def test_per_tick_rewards_other_view_and_win() -> None:
    """Seen from fighter 1, gains and losses swap; the win reward lands at the end."""
    damage, stocks = fight()
    weights = RewardWeights(damage=0.01, life=1.0, self_destruct=1.0, win=2.0)
    rewards, totals = per_tick_rewards(damage, stocks, 1, weights)
    assert totals["lives_taken"] == 2.0 and totals["lives_lost"] == 0.0
    assert totals["won"] == 1.0  # fighter 1 ends with more lives
    assert rewards[-1] == pytest.approx(1.0 + 2.0)  # a life taken, plus the win


def test_per_tick_rewards_rejects_bad_input() -> None:
    """Wrong shapes, too few ticks and a bad view are errors."""
    with pytest.raises(ValueError):
        per_tick_rewards(np.zeros((5, 3)), np.zeros((5, 3)), 0, RewardWeights())
    with pytest.raises(ValueError):
        per_tick_rewards(np.zeros((1, 2)), np.zeros((1, 2)), 0, RewardWeights())
    with pytest.raises(ValueError):
        per_tick_rewards(np.zeros((5, 2)), np.zeros((5, 2)), 2, RewardWeights())


def test_generalized_advantages_limits() -> None:
    """With lambda 1: returns minus values. With lambda 0: one-step surprises."""
    rewards = np.array([1.0, 0.0, 2.0])
    values = np.array([0.5, 0.2, 1.0])

    advantages, targets = generalized_advantages(rewards, values, 0.9, 1.0)
    returns = np.array([1.0 + 0.9 * 0.0 + 0.81 * 2.0, 0.0 + 0.9 * 2.0, 2.0])
    assert advantages == pytest.approx(returns - values)
    assert targets == pytest.approx(returns)

    advantages, _ = generalized_advantages(rewards, values, 0.9, 0.0)
    one_step = rewards + 0.9 * np.array([0.2, 1.0, 0.0]) - values
    assert advantages == pytest.approx(one_step)


def test_generalized_advantages_rejects_mismatch() -> None:
    """Rewards and values must line up."""
    with pytest.raises(ValueError):
        generalized_advantages(np.zeros(3), np.zeros(4), 0.99, 0.95)


@pytest.mark.parametrize("actions", [64, 65, 100, 129, 500])
def test_plan_chunks_scores_every_action_once(actions: int) -> None:
    """Every action is scored by exactly one chunk, and every chunk fits the match.

    Args:
        actions: Number of actions in the match.
    """
    length, burn = 64, 16
    plans = plan_chunks(3, actions, length, burn)
    counts = np.zeros(actions, int)
    for plan in plans:
        assert plan.match == 3
        assert 0 <= plan.start and plan.start + length <= actions
        assert plan.start <= plan.score_from < plan.score_to <= plan.start + length
        counts[plan.score_from : plan.score_to] += 1
    assert (counts == 1).all()

    first, *rest = plans
    assert (
        first.start == 0 and first.score_from == 0
    )  # scored from tick 0, like a live match
    for plan in rest:
        assert plan.score_from - plan.start >= burn  # later chunks have context


def test_plan_chunks_short_match_and_bad_burn() -> None:
    """A match shorter than one chunk gives no chunks; burn must fit the chunk."""
    assert plan_chunks(0, 10, 64, 16) == []
    with pytest.raises(ValueError):
        plan_chunks(0, 100, 64, 64)


def test_masked_mean() -> None:
    """Only selected entries count; nothing selected gives 0."""
    values = torch.tensor([1.0, 2.0, 100.0])
    assert masked_mean(values, torch.tensor([True, True, False])).item() == 1.5
    assert masked_mean(values, torch.zeros(3, dtype=torch.bool)).item() == 0.0


def test_clipped_policy_loss_at_ratio_one() -> None:
    """With unchanged probabilities the loss is minus the mean advantage."""
    logp = torch.log(torch.tensor([0.2, 0.5, 0.3]))
    advantages = torch.tensor([1.0, -2.0, 0.5])
    scored = torch.ones(3, dtype=torch.bool)
    loss, diagnostics = clipped_policy_loss(logp, logp, advantages, scored, 0.2)
    assert loss.item() == pytest.approx(-advantages.mean().item())
    assert diagnostics["clip_fraction"].item() == 0.0
    assert diagnostics["approx_kl"].item() == pytest.approx(0.0)


def test_clipped_policy_loss_stops_pushing_past_the_clip() -> None:
    """A good action already twice as likely gets no further push."""
    old_logp = torch.log(torch.tensor([0.1]))
    new_logp = torch.log(torch.tensor([0.2])).requires_grad_(True)
    loss, diagnostics = clipped_policy_loss(
        new_logp, old_logp, torch.tensor([1.0]), torch.tensor([True]), 0.2
    )
    loss.backward()
    assert new_logp.grad is not None and new_logp.grad.abs().item() == 0.0
    assert diagnostics["clip_fraction"].item() == 1.0


def test_reference_kl() -> None:
    """Zero when the policy matches the reference, positive otherwise."""
    logp = torch.log(torch.tensor([0.2, 0.5]))
    scored = torch.ones(2, dtype=torch.bool)
    assert reference_kl(logp, logp, scored).item() == pytest.approx(0.0)
    other = torch.log(torch.tensor([0.4, 0.1]))
    assert reference_kl(logp, other, scored).item() > 0.0


def test_value_head_shape_and_config() -> None:
    """The critic gives one value per tick."""
    head = ValueHead(32, hidden=16)
    assert head(torch.zeros(2, 5, 32)).shape == (2, 5)
    assert head.config() == {"width": 32, "hidden": 16}


def test_explained_variance() -> None:
    """Perfect predictions explain all, the mean none; constant targets give NaN."""
    target = np.array([1.0, 2.0, 3.0])
    assert explained_variance(target, target) == pytest.approx(1.0)
    assert explained_variance(np.full(3, target.mean()), target) == pytest.approx(0.0)
    assert np.isnan(explained_variance(np.zeros(3), np.ones(3)))
