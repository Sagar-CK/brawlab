"""Draw the three replay style measures for the matched development checkpoints."""

import csv

from analysis.replay_figures import BLUE, GRAY, OUT, PARENT, PPO_DEV, TEAL, plt, save


def main():
    with (OUT / "study-rates.csv").open() as f:
        rates = {
            r["policy"]: r
            for r in csv.DictReader(f)
            if r["suite"] == "development" and r["group_by"] == "all"
        }
    policies = [PARENT, *[f"ppo{n}" for n in PPO_DEV], "selfplay256", "selfplay512"]
    labels = [
        "Imitation, 4 h",
        *[f"PPO {n:,}" for n in PPO_DEV],
        "Self-play 256",
        "Self-play 512",
    ]
    colors = [GRAY, *[BLUE for _ in PPO_DEV], TEAL, TEAL]
    metrics = [
        (
            "self_destruct_share",
            "Lives lost below\n50 damage (%)",
            100,
            [0, 10, 20, 30],
        ),
        ("move_variety", "Effective number\nof attack types", 1, [0, 2, 4, 6, 8, 10]),
        (
            "weapon_pickup_rate",
            "Weapon visits ending\nin a pickup (%)",
            100,
            [0, 25, 50, 75, 100],
        ),
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 3.35), sharey=True, layout="constrained"
    )
    for ax, (metric, title, scale, ticks) in zip(axes, metrics):
        ax.set_title(title, fontsize=10, loc="left", pad=8)
        for y, (p, color) in enumerate(zip(policies, colors)):
            ax.plot(float(rates[p][metric]) * scale, y, "o", color=color, markersize=5)
        ax.set_xticks(ticks)
        ax.set_xlim(ticks[0] - 0.02 * ticks[-1], ticks[-1] * 1.03)
        ax.grid(axis="x", color="#d8dde2", linewidth=0.6)
        for y in (0.5, len(labels) - 2.5):
            ax.axhline(y, color="#e4e7eb", linewidth=0.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].set_ylim(len(labels) - 0.55, -0.55)
    save(fig, OUT, "development-style")


if __name__ == "__main__":
    main()
