"""Plot damage dealt on matched fixtures in the two seven-level evaluations."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import LEVELS, checkpoint_labels, heat, plt


def main():
    with (HERE.parent / "damage-by-stage/summary.csv").open() as stream:
        data = {(r["arm"], r["opponents"]): r for r in csv.DictReader(stream)
                if r["suite"] == "Shared development"}
    steps = (32, 128, 256, 512, 1024, 2048)
    arms = ["w256-h32-entity-s101-4h", *(f"PPO · {n} games" for n in steps)]
    development = []
    bank = []
    review = json.loads((HERE.parent / "reopened-bank/review.json").read_bytes())
    for level in LEVELS.values():
        rows = [data[arm, level] for arm in arms]
        assert all(int(row["games"]) == 10 for row in rows)
        development.append([float(row["damage_dealt"]) for row in rows])
        groups = [review[level][arm] for arm in ("imitation", "ppo2048", "ppo4096")]
        assert all(group["games"] == 100 for group in groups)
        bank.append([group["means"]["damage_dealt"] for group in groups])

    high = 100 * np.ceil(max(np.max(development), np.max(bank)) / 100)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.7), gridspec_kw={"width_ratios": [7, 3]})
    fig.subplots_adjust(left=.08, right=.985, top=.73, bottom=.11, wspace=.075)
    fig.suptitle("Damage dealt per game", x=.08, y=.99, ha="left", fontweight="semibold")
    heat(axes[0], "Development · 10 games per bot", development,
         checkpoint_labels([0, *steps]), high=high, decimals=0)
    heat(axes[1], "Reopened bank · 100 games per bot", bank, checkpoint_labels([0, 2048, 4096]),
         rows=[""] * len(LEVELS), high=high, decimals=0)
    for ax in axes:
        ax.set_xlabel("Cumulative PPO training games", labelpad=8)
    fig.savefig(HERE / "damage-by-bot.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
