"""Plot PPO training returns and the three evaluation suites."""

import csv
import json
from pathlib import Path

import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, FAINT, LEVELS, MUTED, checkpoint_labels, heat, plt


def matched_scores():
    with (HERE / "matches.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    checkpoints = {}
    for games in sorted({int(r["training_games"]) for r in rows}):
        group = [r for r in rows if int(r["training_games"]) == games]
        scores = {(int(r["level"]), r["setup_id"], int(r["policy_slot"])): float(r["match_points"])
                  for r in group}
        assert len(scores) == len(group) == 70
        checkpoints[games] = scores
    return checkpoints


def compare(scores, baseline):
    assert scores.keys() == baseline.keys()
    sampled = np.zeros(50_000)
    rng = np.random.default_rng(101)
    for level in LEVELS:
        setups = sorted({setup for diff, setup, slot in scores if diff == level})
        assert len(setups) == 5
        differences = [sum(scores[level, setup, slot] - baseline[level, setup, slot]
                           for slot in (0, 1)) for setup in setups]
        sampled += rng.choice(differences, size=(len(sampled), 5)).sum(axis=1)
    low, high = np.quantile(sampled, [0.025, 0.975])
    return sum(scores.values()) - sum(baseline.values()), low, high


def main():
    scores = matched_scores()
    development = list(scores)
    followup = json.loads((HERE.parent / "chosen-followup-20261201/review.json").read_bytes())
    chosen = {int(n): followup["comparison"][n] for n in followup["checkpoints"]}
    checkpoints = sorted(set(development) | set(chosen))
    published = json.loads((HERE / "review.json").read_bytes())["checkpoints"]
    fig = plt.figure(figsize=(12.2, 5.15))
    panels = fig.add_gridspec(2, 2, width_ratios=(1, 1.55), left=.065, right=.99,
                              top=.80, bottom=.14, hspace=.82, wspace=.44)
    curve = fig.add_subplot(panels[0, 0])
    reward = fig.add_subplot(panels[1, 0], sharex=curve)
    levels = fig.add_subplot(panels[:, 1])
    for games in development[1:]:
        gain, low, high = compare(scores[games], scores[0])
        result = published[str(games)]
        assert (gain, low, high) == (result["paired_difference"], result["paired_95_low"], result["paired_95_high"])
        curve.plot([games, games], [low, high], color=BLUE, alpha=.28, linewidth=5, solid_capstyle="round")
        curve.plot(games, gain, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    curve.axhline(0, color=FAINT, linewidth=1)
    curve.set_title("Points gained over imitation · 70 games")
    curve.tick_params(axis="x", labelsize=8.5)
    curve.set_yticks([0, 15, 30])
    curve.set_ylim(-6, 34)
    curve.tick_params(axis="y", colors=MUTED)
    curve.grid(axis="y")

    with (HERE / "training-returns.csv").open() as stream:
        returns = [(int(r["training_games"]), float(r["trailing_128_mean"]))
                   for r in csv.DictReader(stream) if r["trailing_128_mean"]]
    assert returns[0][0] == 128 and returns[-1][0] == checkpoints[-1]
    reward.plot(*zip(*returns), color=BLUE, linewidth=1.5)
    games, final_return = returns[-1]
    reward.plot(games, final_return, "o", color=BLUE, markersize=5)
    reward.set_title("Mean training reward · last 128 games")
    reward.set_xscale("log", base=2)
    reward.set_xticks(checkpoints[1:], [f"{n:,}" for n in checkpoints[1:]])
    reward.minorticks_off()
    reward.set_xlim(checkpoints[1] / 1.25, checkpoints[-1] * 1.25)
    reward.tick_params(axis="x", labelsize=8.5)
    reward.set_xlabel("Cumulative PPO training games")
    reward.set_yticks([-4, 0, 4])
    reward.grid(axis="y")

    grid = []
    for level in LEVELS:
        row = []
        for games in checkpoints:
            points = [v for (diff, _, _slot), v in scores.get(games, {}).items() if diff == level]
            row.append(100 * np.mean(points) if points else np.nan)
        grid.append(row)
    grid.append([100 * chosen[n]["match_points_per_game"] if n in chosen else np.nan for n in checkpoints])
    bank = json.loads((HERE.parent / "reopened-bank/review.json").read_bytes())["All"]
    bank_arms = {0: "imitation", 2048: "ppo2048", 4096: "ppo4096"}
    grid.append([100 * bank[bank_arms[n]]["points"] / bank[bank_arms[n]]["games"]
                 if n in bank_arms else np.nan for n in checkpoints])
    heat(levels, "Share of match points (%)", np.round(grid, 1),
         checkpoint_labels(checkpoints),
         rows=[*LEVELS.values(), "Fresh Chosen (100)", "All levels (700)"], high=100)
    levels.set_xlabel("Cumulative PPO training games", labelpad=8)
    levels.axhline(len(LEVELS) - .5, color="white", linewidth=5)
    fig.savefig(HERE / "learning-curve.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
