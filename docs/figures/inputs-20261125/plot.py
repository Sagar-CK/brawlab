"""Plot the four policies on the same ten games at each difficulty."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, GRAY, LEVELS, bars, plt

FULL = "w256-h32-entity-s101-4h"
PANELS = [
    (FULL, "Full inputs", BLUE),
    (FULL + "-loose-weapons", "Loose weapons hidden", BLUE),
    (FULL + "-opponent-buttons", "Opponent buttons hidden", BLUE),
    ("chosen-reference", "Chosen bot", GRAY),
]

results = json.loads((HERE / "review.json").read_text())["results"]
fig, axes = plt.subplots(2, 2, figsize=(7.7, 5.6), sharey=True)
fig.subplots_adjust(left=.11, right=.98, top=.93, bottom=.02, wspace=.1, hspace=.3)
for axis, (arm, label, color) in zip(axes.flat, PANELS):
    bars(axis, label, [results[arm]["by_level"][str(level)] for level in LEVELS], 10, color)
fig.savefig(HERE / "points-by-opponent.png")
plt.close(fig)
