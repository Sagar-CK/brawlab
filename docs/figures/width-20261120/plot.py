"""Plot the four-hour seed-101 comparison from the scored development games."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, INK, LEVELS, TRACK, bars, plt

ARMS = (
    ("w256-s101-4h", "Width 256", BLUE),
    ("w512-s101-4h", "Width 512", BLUE),
    ("chosen-reference", "Chosen bot", GRAY),
)


def plot(rows):
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3), sharey=True)
    fig.subplots_adjust(left=.1, right=.99, top=.86, bottom=.03, wspace=.12)
    for ax, (arm, label, color) in zip(axes, ARMS):
        wins = []
        for level in LEVELS:
            outcomes = Counter(r["outcome"] for r in rows if r["arm"] == arm and int(r["level"]) == level)
            assert sum(outcomes.values()) == 50
            wins.append(outcomes["win"])
        bars(ax, label, wins, 50, color)
    fig.savefig(HERE / "wins-by-opponent.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 1.7))
    fig.subplots_adjust(left=.15, right=.98, top=.97, bottom=.2)
    medians = []
    for arm, _, _ in ARMS[:2]:
        times = [float(r["median_decision_ms"]) for r in rows if r["arm"] == arm]
        assert len(times) == 350
        medians.append(median(times))
    for y, ms in enumerate(medians):
        ax.plot([0, ms], [y, y], color=BLUE, linewidth=9, solid_capstyle="round")
        ax.annotate(f"{ms:.1f} ms", (ms, y), xytext=(12, 0), textcoords="offset points", va="center", color=INK)
    ax.axvline(16, color=TRACK, linewidth=1.2, zorder=0)
    ax.set(xlim=(-.4, max(medians) * 1.26), ylim=(1.6, -.6), xticks=[16], xticklabels=["one tick, 16 ms"],
           yticks=[0, 1], yticklabels=[arm[1] for arm in ARMS[:2]])
    fig.savefig(HERE / "decision-time.png")
    plt.close(fig)


if __name__ == "__main__":
    with (HERE / "matches.csv").open(newline="") as source:
        plot(list(csv.DictReader(source)))
