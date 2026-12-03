import numpy as np
import torch

from brawl_lab.success_weights import HORIZON, action_weights, aligned_weights


def test_success_follows_applied_control_and_stops_at_match_boundary():
    damage = np.zeros((HORIZON + 3, 2))
    stocks = np.full_like(damage, 3)
    damage[-2:, 1] = 100
    weight = action_weights(damage, stocks, None)
    assert weight[1, 0] == weight[-1, 0] == 1
    np.testing.assert_allclose(weight[[2, -2], 0], 2 ** 0.5)
    np.testing.assert_allclose(weight.prod(axis=1), 1, rtol=1e-6)

    stocks[-2:, 1] -= 1
    np.testing.assert_equal(action_weights(damage, stocks, None)[-2], [2, .5])
    damage[-1] = [np.nan, 0]
    np.testing.assert_equal(action_weights(damage, stocks, 1)[-1], [.5, 2])


def test_neutral_rewards_preserve_cross_entropy_and_gradient_across_microbatches():
    per_tick = torch.tensor([[.5, 1, 2, .5], [1, .5, 1, 2]])
    valid = torch.tensor([[[True, True], [False, True]], [[True, False], [True, True]]])
    weight = aligned_weights(per_tick, valid)
    torch.testing.assert_close(weight, torch.tensor([[[1., 2.], [0., .5]], [[.5, 0.], [1., 2.]]]))
    torch.testing.assert_close(aligned_weights(torch.ones_like(per_tick), valid), valid.float())
    loss = torch.rand_like(weight, requires_grad=True)
    denom = weight.sum((0, 1))
    together = ((loss * weight).sum((0, 1)) / denom).mean()
    split = sum(((p * w).sum((0, 1)) / denom).mean() for p, w in zip(loss.split(1), weight.split(1)))
    torch.testing.assert_close(torch.autograd.grad(together, loss)[0], torch.autograd.grad(split, loss)[0])
