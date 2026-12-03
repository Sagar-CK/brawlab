"""Match points on the ten frozen games at each bot difficulty."""
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, LEVELS, bars, plt

ARMS = (
    ("w256-h32-entity-s101-4h", "Entity attention", BLUE),
    ("w256-h32-s101-4h", "Pooled", BLUE),
    ("chosen-reference", "Chosen bot", GRAY),
)
points = Counter()
with (HERE / "matches.csv").open() as source:
    for row in csv.DictReader(source):
        points[row["arm"], int(row["level"])] += float(row["match_points"])

fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3), sharey=True)
fig.subplots_adjust(left=.1, right=.99, top=.86, bottom=.03, wspace=.12)
for axis, (arm, title, color) in zip(axes, ARMS):
    bars(axis, title, [points[arm, level] for level in LEVELS], 10, color)
fig.savefig(HERE / "points-by-opponent.png")
plt.close(fig)
