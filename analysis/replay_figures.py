"""Plot the published replay tables and calculate paired changes without the private archive."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.arena_eval_utils import BOOTSTRAP_SAMPLES, draw_setup_weights
from analysis.replay_archive import MEASURES, OUT, PARENT, PPO_DEV, write_csv

BANK = (PARENT, "ppo2048", "ppo4096")
BLUE = "#176ab0"
TEAL = "#007467"
GRAY = "#606975"
BANK_COLORS = (GRAY, "#669ac5", BLUE)
BANK_NAMES = ("Imitation · 4 h", "PPO · 2,048", "PPO · 4,096")
RATE = {"win", "clean_win", "close_game"}
LABELS = {"win": "Games won (%)", "clean_win": "Clean wins (%)", "close_game": "Close games (%)",
          "damage_dealt": "Damage dealt", "damage_taken": "Damage taken", "net_damage": "Net damage",
          "stock_margin": "Stock margin", "seconds": "Game length (s)", "decision_median_ms": "Decision time (ms)"}

# mDisplayName in the replay header. The tables preserve the engine's original key.
STAGE_NAMES = {
    "SmallBlackguard": "Small Blackguard Keep", "SmallBrawlhaven": "Small Brawlhaven",
    "SmallDragon": "Shadowscar Landing", "SmallEnigma": "Small Enigma", "SmallFangwild": "Small Fangwild",
    "SmallFortress": "Small Mammoth Fortress", "SmallGalvanPrime": "Small Galvan Prime",
    "SmallGreatHall": "Small Great Hall", "SmallKingsPass": "Small Kings Pass",
    "SmallRefineryDoors": "Small Theed Generator", "SmallSeven": "Small Wasteland",
    "SmallStadium": "Small Thundergard Stadium", "SmallTemple": "Small Grumpy Temple",
}


def paired_changes(rows):
    indexed = defaultdict(dict)
    for r in rows:
        indexed[r["suite"], r["policy"]][r["setup_id"], r["slot"]] = r
    comparisons = [("700-game bank", BANK), ("fresh Chosen", BANK[1:]),
                   ("development", (PARENT, *(f"ppo{n}" for n in PPO_DEV), "selfplay256", "selfplay512")),
                   ("platform Dummy", ("ppo4096", "selfplay256", "selfplay512")),
                   ("transfer Chosen", ("ppo4096", "selfplay256", "selfplay512"))]
    metrics = ("match_points", *MEASURES)
    result = []
    for suite, sequence in comparisons:
        for left, right in zip(sequence, sequence[1:]):
            a, b = indexed[suite, left], indexed[suite, right]
            if not a or a.keys() != b.keys():
                raise ValueError(f"Missing paired fixtures for {suite}: {left}, {right}")
            strata = defaultdict(list)
            for (setup, slot), x in sorted(a.items()):
                y = b[setup, slot]
                if any(x[k] != y[k] for k in ("seed", "stage", "opponent")):
                    raise ValueError(f"Different paired fixtures at {suite}/{setup}/{slot}")
                if slot == "0":
                    strata[x["opponent"]].append(setup)
            weights = draw_setup_weights(np.random.default_rng(101), strata, BOOTSTRAP_SAMPLES)
            deltas = []
            for setups in strata.values():
                for setup in setups:
                    left_rows = [a[setup, slot] for slot in ("0", "1")]
                    right_rows = [b[setup, slot] for slot in ("0", "1")]
                    deltas.append([sum(float(y[k]) - float(x[k]) for x, y in zip(left_rows, right_rows))/2
                                   for k in metrics])
            d = np.array(deltas)
            limits = np.quantile(weights @ d, [0.025, 0.975], axis=0)
            for i, k in enumerate(metrics):
                result.append(dict(suite=suite, earlier=left, later=right, games=len(a), setups=len(d),
                                   metric=k, difference=d[:, i].mean(), low=limits[0, i], high=limits[1, i]))
    return result


def save(fig, root, name):
    fig.savefig(root / f"{name}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(root / f"{name}.png", dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metrics_plot(ax, values, labels, colors, title, limits=None, decimals=0):
    y = np.arange(len(values))
    ax.scatter(values, y, color=colors, s=34, zorder=3)
    for x, pos in zip(values, y):
        ax.annotate(f"{x:.{decimals}f}", (x, pos), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y)-.5, -.5)
    ax.set_title(title, loc="left")
    if limits:
        ax.set_xlim(limits)
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUT)
    args = parser.parse_args()
    root = args.data
    with gzip.open(root / "games.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    write_csv(root / "paired-changes.csv", paired_changes(rows))
    with (root / "summary.csv").open() as f:
        table = {(r["suite"], r["policy"], r["group_by"], r["group"]): r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlepad": 8, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#cdd1d4", "grid.color": "#e6e8ea",
                         "axes.axisbelow": True, "xtick.color": "#48545f", "ytick.color": "#353e48"})

    def series(suite, policies, metric, dimension="all", group="All"):
        factor = 100 if metric in RATE else 1
        return [factor * float(table[suite, p, dimension, group][metric]) for p in policies]

    # Direct labels and identical denominators make this suitable at one-column width.
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 1.9), layout="constrained")
    for i, (ax, k, limit) in enumerate(zip(axes, ("clean_win", "close_game", "seconds"),
                                           ((0, 80), (0, 25), (0, 255)))):
        metrics_plot(ax, series("700-game bank", BANK, k), BANK_NAMES if i == 0 else ("",)*3,
                     BANK_COLORS, LABELS[k], limit, 1 if k in RATE else 0)
    save(fig, root, "bank-finishes")

    policies = [PARENT] + [f"ppo{n}" for n in PPO_DEV] + ["selfplay256", "selfplay512"]
    x = np.arange(len(policies))
    ticks = ["Imit.", "32", "128", "256", "512", "1,024", "2,048", "3,072", "4,096", "SP 256", "SP 512"]
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 7.0), sharex=True, layout="constrained")
    for ax, k in zip(axes.flat, LABELS):
        v = series("development", policies, k)
        ax.plot(x[:9], v[:9], "-o", color=BLUE, lw=1.5, ms=4)
        ax.plot(x[8:], v[8:], "-o", color=TEAL, lw=1.5, ms=4)
        ax.scatter([0], [v[0]], color=GRAY, zorder=4)
        ax.scatter([x[8]], [v[8]], color=BLUE, zorder=4)
        ax.set_title(LABELS[k], loc="left")
        ax.grid(axis="y")
        if k in RATE:
            ax.set_ylim(-3, 103)
        ax.set_xticks(x, ticks, rotation=50, ha="right", fontsize=8)
    save(fig, root, "development-profile")

    stages = sorted((r[3] for r in table if r[:3] == ("700-game bank", PARENT, "stage")), key=STAGE_NAMES.__getitem__)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(8.1, 4.2), layout="constrained")
    y = np.arange(len(stages))
    for i, (ax, p, title) in enumerate(zip(axes, BANK, BANK_NAMES)):
        values = [series("700-game bank", [p], "win", "stage", s)[0] for s in stages]
        ax.hlines(y, 0, values, color=BANK_COLORS[i], alpha=.25)
        ax.scatter(values, y, c=BANK_COLORS[i], s=19)
        ax.set_title(title, loc="left")
        ax.set_xlim(-2, 103)
        ax.set_xlabel("Games won (%)")
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x")
    axes[0].set_yticks(y, [f"{STAGE_NAMES[s]}  ({table['700-game bank', PARENT, 'stage', s]['games']})" for s in stages],
                       fontsize=8)
    axes[0].invert_yaxis()
    save(fig, root, "bank-stages")

    variants = [("w256-s101-4h", "Width 256 · 64 ticks"), ("w512-s101-4h", "Width 512 · 64 ticks"),
                ("w256-h32-s101-4h", "Width 256 · 32 ticks"), (PARENT, "Entity attention · 4 h"),
                (PARENT+"-loose-weapons", "Loose weapons hidden"), (PARENT+"-opponent-buttons", "Opponent buttons hidden"),
                (PARENT[:-2]+"6h", "Imitation · 6 h"), (PARENT[:-2]+"8h", "Imitation · 8 h"),
                ("w256-h32-entity-s101-success-4h", "Success weighting · 4 h")]
    keys, names = zip(*variants)
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.5), layout="constrained")
    for i, (ax, k, limit) in enumerate(zip(axes, ("clean_win", "net_damage", "decision_median_ms"),
                                           ((0, 48), (-90, 15), (0, 31)))):
        metrics_plot(ax, series("development", keys, k), names if i == 0 else ("",)*len(names),
                     [BLUE if p == PARENT else GRAY for p in keys], LABELS[k], limit, 1 if i != 1 else 0)
    save(fig, root, "imitation-variants")


if __name__ == "__main__":
    main()
