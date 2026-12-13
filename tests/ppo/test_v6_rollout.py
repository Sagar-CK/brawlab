import numpy as np
import pytest
import torch

from brawl_lab import state_v6
from brawl_lab.ppo_v6 import validate_probabilities, windows


@pytest.mark.parametrize("ticks", [1, 32, 128, 129, 330])
def test_ppo_windows_keep_the_live_history_and_score_each_tick(ticks):
    observation = {k: np.arange(ticks) for k in state_v6.PER_TICK}
    observation["static"] = np.array([2, 1, 3, 8])
    visited = []
    for rows, burn, batch in windows(observation, ticks, 32, "cpu"):
        assert burn == min(31, rows.start)
        assert batch["ff"][0].tolist() == list(range(rows.start - burn, rows.stop))
        assert batch["static"].tolist() == [[2, 1, 3, 8]]
        visited.extend(batch["ff"][0, burn:].tolist())
    assert visited == list(range(ticks))


def test_replay_check_detects_one_wrong_action_in_a_long_match():
    old = torch.zeros(10000)
    new = old.clone()
    new[-1] = -0.1
    with pytest.raises(ValueError, match="sampled action probability mismatch"):
        validate_probabilities(old, new)
