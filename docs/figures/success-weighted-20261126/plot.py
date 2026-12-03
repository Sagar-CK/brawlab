"""Make the published figure from the two audited policies' scores and knockouts."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import DIVERGING, LEVELS, SEQUENTIAL, heat, plt

results = json.loads((HERE / "review.json").read_bytes())["results"]
arms = ("plain", "weighted")

fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.8))
fig.subplots_adjust(left=.13, right=.98, top=.77, bottom=.04, wspace=.14)
panels = [("points", "Match points out of 10", SEQUENTIAL, 0, 10),
          ("stock_margin", "Lives taken minus lives lost", DIVERGING, -30, 30)]
for i, (ax, (metric, title, colors, low, high)) in enumerate(zip(axes, panels)):
    grid = [[results[arm]["by_level"][str(level)][metric] for arm in arms] for level in LEVELS]
    heat(ax, title, grid, ["Ordinary", "Weighted"], LEVELS.values() if i == 0 else [""] * 7,
         colors, low, high, signed=metric == "stock_margin")
fig.savefig(HERE / "points-and-lives.png")
plt.close(fig)
