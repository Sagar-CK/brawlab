"""Effective number of attack types, pooled over observed attacks."""

import numpy as np


def effective_moves(counts: np.ndarray) -> np.ndarray:
    """Turn attack counts into effective moves, 2 to the power of their entropy.

    Args:
        counts: Attack counts per type in the last axis; any leading shape.

    Returns:
        Effective moves for each row; NaN where there are no attacks.
    """
    totals = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = counts / totals
        terms = np.where(shares > 0, shares * np.log2(shares), 0.0)
    entropy = -terms.sum(axis=-1)
    return np.where(totals[..., 0] > 0, 2.0**entropy, np.nan)
