"""Draw a scored replay frame beside a schematic of the same 16-ms tick."""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import INK, plt


def draw_fighter(ax, fighter, color):
    path = np.asarray(fighter["positions"])
    x, y = path[-1]
    ax.plot(*path.T, color=color, alpha=.55, linewidth=2, zorder=2)
    ax.annotate("", xy=path[-4], xytext=path[-10],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                mutation_scale=14, shrinkA=0, shrinkB=0))

    # This icon faces the recorded direction. Limb coordinates are illustrative.
    facing = -1 if fighter["facing_left"] else 1
    for joints in (
        [(2, -120), (-9, -78), (-35, -42), (-23, -12)],
        [(-9, -78), (25, -63), (43, -24)],
        [(2, -119), (-31, -99), (-49, -109)],
        [(2, -119), (26, -92), (52, -108)],
    ):
        offsets = np.array(joints)
        ax.plot(x + facing * offsets[:, 0], y + offsets[:, 1], color=color,
                lw=2.8, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(Circle((x + facing * 9, y - 148), 22, facecolor=color))
    ax.plot(x, y, ".", ms=4, color=color)
    ax.text(x + 96, y - 120, f"{fighter['name']}  ·  {fighter['role']}", color=color,
            fontsize=11.5, va="bottom", weight="semibold")
    ax.text(x + 96, y - 102, f"{fighter['damage']:.0f} damage  ·  {fighter['weapon'].lower()}",
            color=INK, fontsize=9.5, va="top")


def main():
    state = json.loads((HERE / "snapshot.json").read_text())
    fig, (game, obs) = plt.subplots(1, 2, figsize=(12, 3.55))
    fig.subplots_adjust(left=.01, right=.99, bottom=.035, top=.855, wspace=.035)
    game.imshow(plt.imread(HERE / "game-view.jpg"))
    for name, x, y in [("Lin Fei", 303, 90), ("Petra", 441, 232)]:
        game.text(x, y, name, va="center", color="white", fontsize=9.5,
                  bbox=dict(facecolor="#112337", edgecolor="none", alpha=.88,
                            boxstyle="round,pad=.25"))
    game.set_title("Game view", pad=9)
    obs.set_title("Recorded game state", pad=9)
    # Square world units keep the distance ring and both paths to scale.
    obs.set(xlim=(-300, 2700), ylim=(2140, 550), aspect="equal")
    obs.add_patch(Rectangle((-300, 550), 3000, 1590, color="#f3f6f7", zorder=0))
    for segment in state["platforms"]:
        line = np.array([segment["start"], segment["end"]])
        obs.plot(*line.T, color="#515d67", lw=2.2 if segment["solid"] else 1.5,
                 ls="-" if segment["solid"] else (0, (4, 2)), zorder=1)
    x, y = state["pickup"]
    obs.add_patch(Circle((x, y), 100, edgecolor="#785498", facecolor="none",
                         linestyle=(0, (3, 3)), linewidth=1.4, zorder=2))
    obs.scatter(x, y, marker="D", s=33, color="#785498", zorder=3)
    obs.text(x, y - 182, "Weapon pickup", ha="center", color="#613d7e", fontsize=10.5)
    for fighter, color in zip(state["fighters"], ("#14659b", "#a34821"), strict=True):
        draw_fighter(obs, fighter, color)
    for ax in (game, obs):
        ax.axis("off")
    fig.savefig(HERE / "game-state.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
