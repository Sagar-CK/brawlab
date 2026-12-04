"""Draw the matched-fight measures, the edited-input responses and the two sequence figures."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Circle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, FAINT, GRAY, INK, MUTED, SEQUENTIAL, checkpoint_labels, heat, plt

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
    responses = review["edited_inputs"]["percent_per_tick"]
    distances = [str(p["distance"]) for p in moment["placements"]]
    fig = plt.figure(figsize=(12.2, 3.95))
    view = fig.add_axes((.012, .165, .3976, .695))
    panels = fig.add_gridspec(1, 2, left=.4593, right=.988, top=.86, bottom=.165, wspace=.09)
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
    labels = ({0: (0, (8, -15), "left"), 4096: (0, (9, 1), "left")}, {0: (-1, (-2, 10), "right"), 4096: (0, (9, 1), "left")})
    x = [int(d) for d in distances]
    for column, (group, title) in enumerate((("moments holding no direction", "No direction held"),
                                             ("moments holding a direction toward the opponent",
                                              "Holding toward the opponent"))):
        response = responses[group]
        assert tuple(response["checkpoints"]) == CHECKPOINTS
        ax = fig.add_subplot(panels[column])
        for i, games in enumerate(CHECKPOINTS):
            values, low, high = ([response["attack"][d][part][i] for d in distances] for part in ("value", "low", "high"))
            ends = games in (CHECKPOINTS[0], CHECKPOINTS[-1])
            color = GRAY if not i else BLUE if ends else shades[i - 1]
            ax.plot(x, values, color=color, lw=2.6 if ends else 1.1, zorder=3 if ends else 2,
                    marker="o" if ends else None, ms=4.5, solid_capstyle="round")
            if ends:
                ax.fill_between(x, low, high, color=color, alpha=.16, linewidth=0, zorder=1)
                at, offset, align = labels[column][games]
                ax.annotate("Imitation" if not i else f"PPO {games:,}", (x[at], values[at]), xytext=offset,
                            textcoords="offset points", color=MUTED if not i else BLUE, ha=align, va="center",
                            path_effects=halo, zorder=4)
        ax.set(xlim=(60, 840), xticks=x, ylim=(0, 27))
        ax.set_title("Probability of pressing attack (%)" if not column else "", pad=9)
        ax.text(.98, .95, title, transform=ax.transAxes, ha="right", va="top", color=MUTED)
        ax.grid(axis="y")
        ax.tick_params(axis="y", colors=MUTED, labelleft=not column)
    fig.text(.7237, .052, "Opponent distance in the input (units)", color=MUTED, ha="center")
    fig.savefig(HERE / "decisions.png")
    plt.close(fig)


def frames(fig, strip, top):
    """Three film frames across the figure with their top edge at `top`. Returns their bottom edge."""
    image = plt.imread(HERE / strip["image"])
    width, height = strip["frame_width"], strip["frame_height"]
    left, gap = .012, .011
    each = (1 - 2 * left - 2 * gap) / 3
    tall = each * fig.get_figwidth() * height / (width * fig.get_figheight())
    for i, frame in enumerate(strip["frames"]):
        ax = fig.add_axes((left + i * (each + gap), top - tall, each, tall))
        ax.imshow(image[:, i * width:(i + 1) * width], aspect="auto", interpolation="lanczos")
        ax.set_title(frame["label"] + (f" · {frame['seconds']:.1f} s later" if i else ""), pad=8)
        ax.axis("off")
        for who in frame["fighters"] if not i else ():
            ax.text(who["pixel"][0], who["pixel"][1] - 70, who["name"], color="white", fontsize=9.5, ha="center",
                    va="bottom", bbox=dict(facecolor="#112337", edgecolor="none", alpha=.88, boxstyle="round,pad=.25"))
    return top - tall


def grids(fig, review, measures, top):
    """One labeled grid per measure, stacked at the right: checkpoints across, populations down."""
    height, gap = .47 / fig.get_figheight(), .52 / fig.get_figheight()
    columns = checkpoint_labels(CHECKPOINTS)
    for row, (measure, title, high, decimals) in enumerate(measures):
        values = [[review["sequences"][population]["checkpoints"].get(str(games), {}).get(measure, {}).get("value", np.nan)
                   for games in CHECKPOINTS] for population in ("development", "bank")]
        ax = fig.add_axes((.682, top - height - row * (height + gap), .308, height))
        heat(ax, title, np.round(values, decimals), columns if not row else [""] * len(columns),
             rows=("Development (70)", "Bank (700)"), high=high, decimals=decimals)
        if row:
            ax.set_title(title, pad=7)
            ax.tick_params(axis="x", length=0, pad=0)
        if row == len(measures) - 1:
            ax.set_xlabel("Cumulative PPO training games", labelpad=8)


def strings(review):
    strips = json.loads((HERE / "strips.json").read_bytes())
    fig = plt.figure(figsize=(12.2, 6.6))
    base = frames(fig, strips["string"], .944)
    pairs = review["sequences"]["bank"]["two_attack_strings_per_game"]
    assert pairs["checkpoints"][0] == CHECKPOINTS[0] and pairs["checkpoints"][-1] == CHECKPOINTS[-1]
    names = [name for name in pairs if name != "checkpoints"]
    ax = fig.add_axes((.185, .1, .385, base - .1 - .13))
    for row, name in enumerate(names):
        ends = sorted(((pairs[name]["value"][0], GRAY, MUTED), (pairs[name]["value"][-1], BLUE, BLUE)))
        ax.plot([ends[0][0], ends[1][0]], [row, row], color=FAINT, lw=2.4, solid_capstyle="round", zorder=1)
        for (value, color, ink), side, align in zip(ends, (-1, 1), ("right", "left")):
            ax.plot(value, row, "o", color=color, ms=7.5, zorder=2)
            ax.annotate(f"{value:.2f}", (value, row), xytext=(side * 9, 0), textcoords="offset points", color=ink,
                        ha=align, va="center")
        if not row:
            for (value, _, ink), label in zip(ends, ("Imitation", "PPO 4,096")):
                ax.annotate(label, (value, row), xytext=(0, 10), textcoords="offset points", color=ink, ha="center")
    ax.set(xlim=(-.26, 2.34), ylim=(len(names) - .45, -1), xticks=np.arange(0, 2.1, .5), yticks=range(len(names)),
           yticklabels=[name.replace("_", " ").replace(" then ", " → ").capitalize() for name in names])
    ax.set_title("Two-attack strings (per game)", x=-.435)
    ax.grid(axis="x")
    grids(fig, review, (("follow_ups_percent", "Landed attacks that follow another (%)", 40, 0),
                        ("off_stage_hits_percent", "Landed attacks on an opponent off the stage (%)", 32, 0),
                        ("launches_by_follow_up_percent", "Launches by a follow-up (%)", 55, 0)), base - .165)
    fig.savefig(HERE / "strings.png")
    plt.close(fig)


def dodges(review):
    strips = json.loads((HERE / "strips.json").read_bytes())
    fig = plt.figure(figsize=(12.2, 7.6))
    base = frames(fig, strips["dodge"], .951)
    response = review["dodge_response"]["development"]
    assert tuple(response["checkpoints"]) == CHECKPOINTS
    ticks = response["ticks"]
    panels = fig.add_gridspec(1, 2, left=.034, right=.562, top=base - .125, bottom=.105, wspace=.09)
    shades = SEQUENTIAL(np.linspace(.42, .82, len(CHECKPOINTS) - 2))
    halo = [patheffects.withStroke(linewidth=3, foreground="white")]
    # Where each end checkpoint's name sits: the tick it labels and the offset from it, in points.
    labels = ({0: (2, (-16, 0), "right"), 4096: (6, (9, 9), "left")}, {0: (2, (-9, 3), "right"), 4096: (8, (10, 10), "left")})
    for column, (band, title) in enumerate((("threats that start within 300 units", "Attack starts within 300 units"),
                                            ("threats that start 300 to 600 units away", "Attack starts 300 to 600 units away"))):
        ax = fig.add_subplot(panels[column])
        for i, games in enumerate(CHECKPOINTS):
            curve = response["percent_by_tick"][band][str(games)]
            ends = games in (CHECKPOINTS[0], CHECKPOINTS[-1])
            color = GRAY if not i else BLUE if ends else shades[i - 1]
            ax.plot(ticks, curve["value"], color=color, lw=2.6 if ends else 1.1, zorder=3 if ends else 2,
                    solid_capstyle="round")
            if ends:
                ax.fill_between(ticks, curve["low"], curve["high"], color=color, alpha=.16, linewidth=0, zorder=1)
                at, offset, align = labels[column][games]
                ax.annotate("Imitation" if not i else f"PPO {games:,}", (at, curve["value"][ticks.index(at)]),
                            xytext=offset, textcoords="offset points", color=MUTED if not i else BLUE, ha=align,
                            va="center", path_effects=halo, zorder=4)
        ax.axvline(0, color=FAINT, lw=1, zorder=0)
        ax.set(xlim=(-8, 28), xticks=range(-8, 29, 4), ylim=(0, 29))
        ax.set_title("Probability of pressing Dodge (%)" if not column else "", pad=9)
        ax.text(.98, .95, title, transform=ax.transAxes, ha="right", va="top", color=MUTED)
        ax.grid(axis="y")
        ax.tick_params(axis="y", colors=MUTED, labelleft=not column)
    fig.text(.298, .034, "Ticks since the opponent’s attack started", color=MUTED, ha="center")
    grids(fig, review, (("threats_dodged_percent", "Threats dodged (%)", 100, 0),
                        ("clean_dodges_answered_percent", "Clean dodges answered (%)", 100, 0),
                        ("trips_below_per_game", "Trips below the stage (per game)", 6, 1),
                        ("trips_below_returned_percent", "Trips below the stage that return (%)", 100, 0)), base - .142)
    fig.savefig(HERE / "dodges.png")
    plt.close(fig)


def main():
    review = json.loads((HERE / "review.json").read_bytes())
    figures = {"fights": fights, "decisions": decisions, "strings": strings, "dodges": dodges}
    for figure in sys.argv[1:] or figures:
        figures[figure](review)


if __name__ == "__main__":
    main()
