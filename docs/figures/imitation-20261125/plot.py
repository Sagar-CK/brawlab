"""Plot the score curve and the seven matchups from the audited results."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, INK, LEVELS, heat, number, plt

hours = (4, 6, 8)
results = json.loads((HERE / "review.json").read_text())["results"]
points = [results[str(h)]["points"] for h in hours]
grid = [[results[str(h)]["by_level"][str(level)]["points"] for h in hours] for level in LEVELS]

fig, (axis, table) = plt.subplots(1, 2, figsize=(8.2, 3.7), gridspec_kw={"width_ratios": [1.18, 1]})
fig.subplots_adjust(left=.07, right=.98, top=.8, bottom=.1, wspace=.42)
axis.set_title("Match points out of 70", pad=14)
axis.set(xlim=(3.5, 8.5), ylim=(0, 70), xticks=hours, yticks=[0, 35, 70])
axis.set_xticklabels([f"{h} hours" for h in hours])
axis.tick_params(axis="y", colors="#6e6e73")
axis.grid(axis="y")
axis.plot(hours, points, color=BLUE, marker="o", markersize=7.5, linewidth=2.2, solid_capstyle="round")
for h, p in zip(hours, points):
    axis.annotate(number(p), (h, p), xytext=(0, 11), textcoords="offset points", ha="center", color=INK)
heat(table, "Points per 10 games", grid, [f"{h} hours" for h in hours])
fig.savefig(HERE / "learning-curve.png")
plt.close(fig)
