"""Plot wins across the ten frozen games for each opponent."""
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, LEVELS, bars, plt

ARMS = [("w256-h32-s101-4h", "32 ticks", BLUE), ("w256-s101-4h", "64 ticks", BLUE),
        ("chosen-reference", "Chosen bot", GRAY)]
with (HERE / "matches.csv").open() as source:
    wins = Counter((r["arm"], int(r["level"])) for r in csv.DictReader(source) if r["outcome"] == "win")

fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3), sharey=True)
fig.subplots_adjust(left=.1, right=.99, top=.86, bottom=.03, wspace=.12)
for ax, (arm, title, color) in zip(axes, ARMS):
    bars(ax, title, [wins[arm, level] for level in LEVELS], 10, color)
fig.savefig(HERE / "wins-by-opponent.png")
plt.close(fig)
