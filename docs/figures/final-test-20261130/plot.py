"""Plot held-out match points from the audited summary."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, LEVELS, bars, plt


def main():
    summaries = json.loads((HERE / "review.json").read_text())["summaries"]
    levels = list(LEVELS.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.95))
    for ax, arm, title, color, labels in (
        (axes[0], "imitation", "Four-hour imitation", GRAY, levels),
        (axes[1], "ppo2048", "After 2,048 PPO games", BLUE, [""] * len(levels)),
    ):
        points = [summaries[level][arm]["points"] for level in levels]
        bars(ax, title, points, 100, color=color, labels=labels)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.045, wspace=0.10)
    fig.savefig(HERE / "points-by-difficulty.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
