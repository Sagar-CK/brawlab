"""Plot paired outcomes and net damage from the audited Chosen games."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from style import BLUE, FAINT, GRAY, INK, MUTED, plt


def main():
    with (HERE / "matches.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    paired = json.loads((HERE / "review.json").read_text())["comparison"]["paired"]
    games = {(int(r["training_games"]), r["setup_id"], int(r["policy_slot"])): r for r in rows}
    counts = {(True, True): 0, (False, True): 0, (True, False): 0, (False, False): 0}
    changes = []
    for setup in sorted({r["setup_id"] for r in rows}):
        differences = []
        for slot in (0, 1):
            old, new = (games[n, setup, slot] for n in (2048, 4096))
            counts[old["outcome"] == "win", new["outcome"] == "win"] += 1
            old_net, new_net = (float(r["damage_dealt"]) - float(r["damage_taken"]) for r in (old, new))
            differences.append(new_net - old_net)
        changes.append(np.mean(differences))

    fig, (wins, damage) = plt.subplots(1, 2, figsize=(8.1, 3.15), width_ratios=(1, 1.17))
    labels = ["Both won", "Only 4,096 won", "Only 2,048 won", "Neither won"]
    wins.barh(range(4), counts.values(), color=[GRAY, BLUE, GRAY, GRAY], height=.55)
    wins.set_yticks(range(4), labels)
    wins.invert_yaxis()
    wins.set_xlim(0, 106)
    wins.set_xticks([])
    wins.set_title("Wins on the same 100 games", loc="left")
    for y, count in enumerate(counts.values()):
        wins.text(count + 2, y, str(count), va="center", color=INK)

    values = np.sort(changes)
    damage.axvline(0, color=FAINT, linewidth=1)
    damage.scatter(values, np.arange(50), s=9, color=GRAY, linewidths=0)
    d = paired["net_damage"]
    damage.hlines(-7, d["low"], d["high"], color=BLUE, linewidth=2.5)
    damage.scatter(d["difference"], -7, color=BLUE, s=25, zorder=3)
    damage.set_title("Change in net damage per game", loc="left")
    damage.set_yticks([-7], ["Mean"])
    damage.set_xlabel("4,096 minus 2,048", color=MUTED)
    damage.set_ylim(-12, 52)
    for ax in (wins, damage):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.subplots_adjust(left=.15, right=.97, bottom=.19, top=.85, wspace=.42)
    fig.savefig(HERE / "chosen-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
