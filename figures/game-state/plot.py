"""Draw a scored replay frame beside a schematic of the same 16-ms tick."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
INK = "#1d1d1f"

for system_font in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"):
    if Path(system_font).exists():
        font_manager.fontManager.addfont(system_font)
installed = {font.name for font in font_manager.fontManager.ttflist}
FONTS = [name for name in ("System Font", "SF Pro Text", "Inter", "Helvetica Neue", "Helvetica", "Arial")
         if name in installed] + ["DejaVu Sans"]
plt.rcParams.update({
    "font.family": FONTS,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "text.color": INK,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def draw_fighter(ax, fighter, color):
    path = np.asarray(fighter["positions"])
    x, y = path[-1]
    ax.plot(*path.T, color=color, alpha=0.55, linewidth=2, zorder=2)
    ax.annotate("", xy=path[-4], xytext=path[-10],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                mutation_scale=14, shrinkA=0, shrinkB=0))

    facing = -1 if fighter["facing_left"] else 1
    for joints in (
        [(2, -120), (-9, -78), (-35, -42), (-23, -12)],
        [(-9, -78), (25, -63), (43, -24)],
        [(2, -119), (-31, -99), (-49, -109)],
        [(2, -119), (26, -92), (52, -108)],
    ):
        offsets = np.array(joints)
        ax.plot(x + facing * offsets[:, 0], y + facing * offsets[:, 1], color=color,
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
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.035, top=0.855, wspace=0.035)
    game.imshow(plt.imread(HERE / "game-view.jpg"))
    for name, x, y in [("Lin Fei", 303, 90), ("Petra", 441, 232)]:
        game.text(x, y, name, va="center", color="white", fontsize=9.5,
                  bbox=dict(facecolor="#112337", edgecolor="none", alpha=0.88,
                            boxstyle="round,pad=.25"))
    game.set_title("Game view", pad=9)
    obs.set_title("Recorded game state", pad=9)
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
