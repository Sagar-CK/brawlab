"""Draw the edited-input responses and the matched-fight measures from the included tables."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, INK, MUTED, SEQUENTIAL, checkpoint_labels, heat, plt

CHECKPOINTS = (0, 32, 128, 256, 512, 1024, 2048, 4096)
# Limb offsets of the schematic fighter, feet at the origin, facing right.
LIMBS = ([(2, -120), (-9, -78), (-35, -42), (-23, -12)], [(-9, -78), (25, -63), (43, -24)],
         [(2, -119), (-31, -99), (-49, -109)], [(2, -119), (26, -92), (52, -108)])


def fighter(ax, x, y, color, scale=1.0, facing=1):
    for joints in LIMBS:
        offsets = np.array(joints) * scale
        ax.plot(x + facing * offsets[:, 0], y - offsets[:, 1], color=color, lw=2.2, solid_capstyle="round",
                solid_joinstyle="round", zorder=5)
    ax.add_patch(Circle((x + facing * 9 * scale, y + 148 * scale), 22 * scale, facecolor=color, zorder=5))


def fights(review):
    with (HERE / "attacks-chosen.csv").open() as stream:
        attacks = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(12.2, 4.1))
    left = fig.add_gridspec(1, 2, left=.012, right=.568, top=.9, bottom=.03, wspace=.045)
    right = fig.add_gridspec(2, 1, left=.682, right=.99, top=.775, bottom=.13, hspace=.6)
    order = np.random.default_rng(0)
    halo = [patheffects.withStroke(linewidth=3, foreground="#f7f8fa")]
    for column, (games, name) in enumerate(((0, "Imitation"), (4096, "PPO 4,096"))):
        rows = [a for a in attacks if int(a["games"]) == games]
        forward, up = (np.array([int(a[k]) for a in rows]) for k in ("forward", "up"))
        landed = np.array([a["landed"] == "1" for a in rows])
        shuffled = order.permutation(len(rows))  # neither colour is systematically drawn on top
        ax = fig.add_subplot(left[column])
        ax.scatter(forward[shuffled], up[shuffled], s=3.4, c=np.where(landed[shuffled], BLUE, GRAY),
                   alpha=.55, linewidths=0, zorder=2)
        ax.add_patch(Circle((0, 0), 300, edgecolor=INK, facecolor="none", linestyle=(0, (3, 3)), linewidth=1, zorder=4))
        fighter(ax, 0, 0, INK)
        box = ax.get_position()  # square units that fill the cell: the height range follows from its shape
        half = 850 * box.height * fig.get_figheight() / (box.width * fig.get_figwidth())
        ax.set(xlim=(-640, 1060), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"{name} · {100 * landed.mean():.0f}% of {len(rows):,} attacks landed", pad=9)
        ax.set_facecolor("#f7f8fa")
        if not column:
            ax.text(.035, .04, "landed", color=BLUE, transform=ax.transAxes)
            ax.text(.185, .04, "missed", color=MUTED, transform=ax.transAxes)
            ax.text(225, 225, "300 units", color=INK, fontsize=9.5, ha="left", va="bottom", path_effects=halo, zorder=6)
    columns = checkpoint_labels(CHECKPOINTS)
    for row, (measure, title) in enumerate((("attacks_landed_percent", "Attacks that land (%)"),
                                            ("airborne_percent", "Time in the air (%)"))):
        values = [[review["fights"][population]["checkpoints"].get(str(games), {}).get(measure, {}).get("value", np.nan)
                   for games in CHECKPOINTS] for population in ("development", "bank")]
        ax = fig.add_subplot(right[row])
        heat(ax, title, np.round(values), columns if not row else [""] * len(columns),
             rows=("Development (70)", "Bank (700)"), high=100)
        if row:
            ax.set_xlabel("Cumulative PPO training games", labelpad=8)
            ax.tick_params(axis="x", length=0, pad=0)
    fig.savefig(HERE / "fights.png")
    plt.close(fig)


def decisions(review):
    moment = json.loads((HERE / "moment.json").read_bytes())
    response = review["edited_inputs"]["percent_per_tick"]["all moments"]
    assert tuple(response["checkpoints"]) == CHECKPOINTS
    distances = [str(p["distance"]) for p in moment["placements"]]
    fig = plt.figure(figsize=(12.2, 3.95))
    grid = fig.add_gridspec(1, 3, width_ratios=(1.66, 1, 1), left=.012, right=.988, top=.86, bottom=.165, wspace=.17)
    view = fig.add_subplot(grid[0])
    # Crop the frame around the fighters and the placements, to the shape of its cell.
    marks = [who["pixel"][0] for who in moment["fighters"]] + [place["pixel"][0] for place in moment["placements"]]
    floor, (left, right) = moment["camera"]["row"], (min(marks) - 130, max(marks) + 130)
    box = view.get_position()
    height = (right - left) * box.height * fig.get_figheight() / (box.width * fig.get_figwidth())
    view.imshow(plt.imread(HERE / "moment.jpg"))
    view.set(xlim=(left, right), ylim=(floor + .32 * height, floor - .68 * height))
    outline = [patheffects.withStroke(linewidth=2.6, foreground="#0b1c2c")]
    for place in moment["placements"]:
        x, y = place["pixel"]
        view.plot(x, y - 26, "o", ms=10, markerfacecolor="none", markeredgecolor="white", markeredgewidth=1.7,
                  path_effects=outline)
        if place["distance"] not in (200, 300):  # these two sit too close to their neighbours to label
            view.text(x, y - 40, f"{place['distance']}", color="white", fontsize=9.5, ha="center", va="bottom",
                      path_effects=outline)
    for who in moment["fighters"]:
        x, y = who["pixel"]
        view.text(x, y - 84, who["name"], color="white", fontsize=9.5, ha="center", va="bottom",
                  bbox=dict(facecolor="#112337", edgecolor="none", alpha=.88, boxstyle="round,pad=.25"))
    view.set_title("Edited opponent positions (units)", pad=9)
    view.axis("off")
    shades = SEQUENTIAL(np.linspace(.42, .82, len(CHECKPOINTS) - 2))
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]
    # Where each end checkpoint's name sits: the point it labels and the offset from it, in points.
    labels = {"attack": {0: (0, (8, -15), "left"), 4096: (0, (9, 1), "left")},
              "jump": {0: (-1, (-2, 9), "right"), 4096: (-1, (-2, 8), "right")}}
    for column, (button, title) in enumerate((("attack", "Probability of pressing attack (%)"),
                                              ("jump", "Probability of pressing Jump (%)")), 1):
        ax = fig.add_subplot(grid[column])
        x = [int(d) for d in distances]
        for i, games in enumerate(CHECKPOINTS):
            values, low, high = ([response[button][d][part][i] for d in distances] for part in ("value", "low", "high"))
            ends = games in (CHECKPOINTS[0], CHECKPOINTS[-1])
            color = GRAY if not i else BLUE if ends else shades[i - 1]
            ax.plot(x, values, color=color, lw=2.6 if ends else 1.1, zorder=3 if ends else 2,
                    marker="o" if ends else None, ms=4.5, solid_capstyle="round")
            if ends:
                ax.fill_between(x, low, high, color=color, alpha=.16, linewidth=0, zorder=1)
                at, offset, align = labels[button][games]
                ax.annotate("Imitation" if not i else f"PPO {games:,}", (x[at], values[at]), xytext=offset,
                            textcoords="offset points", color=MUTED if not i else BLUE, ha=align, va="center",
                            path_effects=halo, zorder=4)
        ax.set_title(title, pad=9)
        ax.set(xlim=(60, 840), xticks=x, ylim=(0, None))
        ax.set_xlabel("Opponent distance in the input (units)", labelpad=7)
        ax.grid(axis="y")
        ax.tick_params(axis="y", colors=MUTED)
    fig.savefig(HERE / "decisions.png")
    plt.close(fig)


def main():
    review = json.loads((HERE / "review.json").read_bytes())
    for figure in sys.argv[1:] or ("fights", "decisions"):
        {"fights": fights, "decisions": decisions}[figure](review)


if __name__ == "__main__":
    main()
