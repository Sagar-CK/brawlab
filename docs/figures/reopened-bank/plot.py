"""Plot all three policies on the same 700 games."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import DIVERGING, LEVELS, checkpoint_labels, heat, plt


def main():
    review = json.loads((HERE / "review.json").read_bytes())
    arms = ("imitation", "ppo2048", "ppo4096")
    columns = checkpoint_labels([0, 2048, 4096])
    points = [[review[level][arm]["points"] for arm in arms] for level in LEVELS.values()]
    damage = [[round(review[level][arm]["means"]["net_damage"]) for arm in arms]
              for level in LEVELS.values()]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.45))
    fig.subplots_adjust(left=.095, right=.985, top=.77, bottom=.12, wspace=.33)
    heat(axes[0], "Match points out of 100", points, columns, high=100)
    heat(axes[1], "Net damage per game", damage, columns, cmap=DIVERGING,
         low=-550, high=550, signed=True)
    for ax in axes:
        ax.set_xlabel("Cumulative PPO training games", labelpad=8)
    fig.savefig(HERE / "points-and-damage.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
