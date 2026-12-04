"""Shared look for the published figures: system sans, one accent color, no chrome."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, FAINT, TRACK = "#1d1d1f", "#6e6e73", "#d2d2d7", "#ededf0"
BLUE, GRAY, RED = "#0071e3", "#8e8e93", "#e8594f"
LEVELS = {1: "Dummy", 3: "Weak", 4: "Easy", 5: "Medium", 6: "Hard", 7: "Extreme", 8: "Chosen"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f5f5f7", "#a9d0f7", BLUE])
DIVERGING = LinearSegmentedColormap.from_list("red-blue", [RED, "#f5f5f7", BLUE])

# San Francisco on a Mac, then the closest installed sans elsewhere.
for system_font in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc"):
    if Path(system_font).exists():
        font_manager.fontManager.addfont(system_font)
installed = {font.name for font in font_manager.fontManager.ttflist}
FONTS = [name for name in ("System Font", "SF Pro Text", "Inter", "Helvetica Neue", "Helvetica", "Arial")
         if name in installed] + ["DejaVu Sans"]
plt.rcParams.update({
    "font.family": FONTS,
    "font.size": 10.5, "axes.titlesize": 12.5, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 12, "axes.labelsize": 10.5, "axes.labelcolor": MUTED,
    "xtick.labelsize": 10, "ytick.labelsize": 10.5, "xtick.color": MUTED, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 8, "text.color": INK, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "grid.color": TRACK, "grid.linewidth": .8, "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 220, "axes.unicode_minus": True,
})


def number(value, signed=False):
    """Format a value with a true minus sign."""
    return (f"{value:+g}" if signed and value else f"{value:g}").replace("-", "−")


def checkpoint_labels(games):
    return ["Imitation\n0" if n == 0 else f"PPO\n{n:,}" for n in games]


def bars(ax, title, values, total, color=BLUE, labels=LEVELS.values(), width=7.5):
    """Draw one rounded progress bar per row, with its value at the right."""
    ax.set_title(title)
    for y, value in enumerate(values):
        ax.plot([0, total], [y, y], color=TRACK, linewidth=width, solid_capstyle="round")
        if value:
            ax.plot([0, value], [y, y], color=color, linewidth=width, solid_capstyle="round")
        ax.text(total * 1.07, y, number(value), va="center", color=INK)
    ax.set(xlim=(-total * .03, total * 1.24), ylim=(len(values) - .4, -.6), xticks=[],
           yticks=range(len(values)), yticklabels=labels)


def heat(ax, title, grid, columns, rows=LEVELS.values(), cmap=SEQUENTIAL, low=0, high=10, signed=False,
         decimals=None):
    """Draw a labeled grid of values, with column names above."""
    grid = np.asarray(grid, dtype=float)
    ax.imshow(grid, cmap=cmap.with_extremes(bad="#f4f4f4"), vmin=low, vmax=high,
              aspect="auto", interpolation="nearest")
    ax.set_title(title, pad=14)
    ax.set_xticks(range(len(columns)), columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(.5, grid.shape[1] - 1), minor=True)
    ax.set_yticks(np.arange(.5, grid.shape[0] - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.4)
    ax.tick_params(axis="x", colors=MUTED)
    for (row, col), value in np.ndenumerate(grid):
        if np.isnan(value):
            ax.text(col, row, "–", ha="center", va="center", color=GRAY)
            continue
        rgb = np.array(cmap((value - low) / (high - low))[:3])
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        dark = np.dot(linear, [.2126, .7152, .0722]) < .32
        label = f"{value:.{decimals}f}" if decimals is not None else number(value, signed)
        ax.text(col, row, label, ha="center", va="center", color="white" if dark else INK)
