"""Training-label weights for the full-input, two-second return-weighted study."""

import io
import json

import numpy as np

HORIZON = 125     # 16 ms between recorded controls.
DAMAGE = 0.005
STOCK = 1.0
TERMINAL = 1.0


def action_weights(damage, stocks, winner):
    """Columns follow fighter order. Event i is the transition ending at applied control i."""
    damage = np.asarray(damage, dtype=np.float64)
    stocks = np.asarray(stocks, dtype=np.float64)
    if damage.shape != stocks.shape or damage.ndim != 2 or damage.shape[1] != 2 or not len(damage):
        raise ValueError("expected a nonempty sequence of both fighters")
    if not np.isfinite(stocks).all() or np.any(np.diff(stocks, axis=0) > 0):
        raise ValueError("invalid recorded stock sequence")
    # Only observed positive damage increments count. Ignore resets and transitions
    # where either endpoint for this fighter is missing.
    delta = np.diff(damage, axis=0)
    gained = np.where(np.isfinite(delta), np.maximum(0, delta), 0)
    lost = -np.diff(stocks, axis=0)
    events = np.zeros(len(damage), np.float64)
    events[1:] = DAMAGE * (gained[:, 1] - gained[:, 0]) + STOCK * (lost[:, 1] - lost[:, 0])
    if winner is not None:
        if winner not in (0, 1):
            raise ValueError("unknown winning fighter")
        events[-1] += TERMINAL if winner == 0 else -TERMINAL
    prefix = np.concatenate(([0.0], np.cumsum(events)))
    ends = np.minimum(np.arange(len(events)) + HORIZON, len(events))
    returns = np.clip(prefix[ends] - prefix[:-1], -1.0, 1.0)
    return np.exp2(np.stack([returns, -returns], axis=-1)).astype(np.float32)


def recording_weights(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as recording:
        report = json.loads(str(recording["report"]))
        if report.get("diagnostic_only"):
            raise ValueError("expected a completed training recording")
        ids = sorted(map(int, report["entities"]))
        winners = list(map(int, report["winners"]))
        if len(ids) != 2 or len(set(winners)) != len(winners) or not set(winners) <= set(ids):
            raise ValueError("unexpected fighter IDs in the terminal result")
        # An empty or joint winner list gives neither fighter a terminal bonus.
        winner = ids.index(winners[0]) if len(winners) == 1 else None
        fields = list(recording["fields"].astype(str))
        state = recording["state"]
        return action_weights(state[..., fields.index("damage")], state[..., fields.index("stocks")], winner)


def aligned_weights(per_tick, valid):
    """Match the frozen trainer's t+1 ... t+chunk action targets for each head."""
    _, seq, heads = valid.shape
    weights = per_tick[:, 1:].unfold(1, heads, 1)
    if weights.shape != valid.shape or weights.shape[1] != seq:
        raise ValueError("success weights and action labels differ in shape")
    return weights * valid
