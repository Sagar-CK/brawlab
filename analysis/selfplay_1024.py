"""Reproduce the self-play extension from per-game scores, without game assets."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.arena_eval_utils import BOOTSTRAP_SAMPLES, BOT_LEVEL_NAMES

RESULTS = Path(__file__).parent / "results"
METRICS = ("match_points", "stock_margin_per_game", "net_damage_per_game", "wins_by_three_lives")


def read_scores():
    arms = defaultdict(dict)
    for directory in ("checkpoint-bank", "selfplay-1024"):
        with (RESULTS / directory / "matches.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                arm = row["arm"]
                if directory == "checkpoint-bank" and arm != "selfplay512":
                    continue
                key = row["setup_id"], int(row["policy_slot"])
                points = float(row["match_points"])
                margin = int(row["stocks_taken"]) - int(row["stocks_lost"])
                damage = float(row["damage_dealt"]) - float(row["damage_taken"])
                if (key in arms[arm] or key[1] not in (0, 1)
                        or points != {"win": 1, "draw": 0.5, "loss": 0}[row["outcome"]]
                        or margin != int(row["stock_margin"]) or damage != float(row["net_damage"])):
                    raise ValueError(f"Invalid game: {arm} {key}")
                game = tuple(row[k] for k in ("level", "seed", "stage", "fighter", "opponent"))
                arms[arm][key] = game, np.array([points, margin, damage, margin == 3])
    return arms


def compare(later, earlier=None, *, bots=False):
    """Resample setup totals, retaining both fighter slots and the same opponent."""
    if earlier is not None and later.keys() != earlier.keys():
        raise ValueError("Different setups across checkpoints")
    strata = defaultdict(set)
    for key, (game, _) in later.items():
        if earlier is not None and earlier[key][0] != game:
            raise ValueError(f"Unmatched game {key}")
        strata[int(game[0]) if bots else 0].add(key[0])
    if set(strata) != (set(BOT_LEVEL_NAMES) if bots else {0}) or len(later) != 100 * len(strata):
        raise ValueError("Incomplete evaluation")

    rng = np.random.default_rng(101)
    draws = np.zeros((BOOTSTRAP_SAMPLES, len(METRICS)))
    scores = {}
    for level, setups in sorted(strata.items()):
        if len(setups) != 50:
            raise ValueError(f"Expected 50 setups at level {level}")
        keys = [(setup, slot) for setup in sorted(setups) for slot in (0, 1)]
        current = np.stack([later[key][1] for key in keys])
        scores[BOT_LEVEL_NAMES.get(level, "duel")] = current[:, 0].sum()
        if earlier is not None:
            current -= np.stack([earlier[key][1] for key in keys])
        paired = current.reshape(50, 2, -1).sum(axis=1)
        draws += paired[rng.integers(50, size=(len(draws), 50))].sum(axis=1)

    scale = np.array([1, len(later), len(later), 1])

    def summary(rows):
        values = np.stack([x[1] for x in rows.values()])
        result = dict(zip(METRICS, (values.sum(axis=0) / scale).tolist()))
        for name, points in (("wins", 1), ("draws", 0.5), ("losses", 0)):
            result[name] = int((values[:, 0] == points).sum())
        return result

    result = {"later": summary(later)}
    if bots:
        result["points_by_opponent"] = scores
    if earlier is not None:
        result["earlier"] = summary(earlier)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0) / scale
    result["change" if earlier is not None else "score"] = {
        name: {"estimate": result["later"][name] - result.get("earlier", {}).get(name, 0),
               "low": low[i], "high": high[i]} for i, name in enumerate(METRICS)
    }
    return result


def report():
    arms = read_scores()
    return {
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "against_selfplay512": compare(arms["duel"]),
        "against_ppo4096": compare(arms["anchor-sp1024"], arms["anchor-sp512"]),
        "against_bots": compare(arms["selfplay1024"], arms["selfplay512"], bots=True),
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
