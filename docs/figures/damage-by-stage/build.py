"""Rebuild damage comparisons from the accepted games of each course experiment."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from style import DIVERGING, heat, plt
ROOT = OUT.parents[2]
RUNS = ROOT / "runs"
FIG = OUT.parent
FROZEN = json.loads((ROOT/"experiments/history-32-20261124/schedule.json").read_bytes())
DIFFICULTIES = {1:"Dummy", 3:"Weak", 4:"Easy", 5:"Medium", 6:"Hard", 7:"Extreme", 8:"Chosen"}
ARMS = {"w256-s101-4h":"Width 256 · 64 ticks", "w512-s101-4h":"Width 512 · 64 ticks",
        "w256-h32-s101-4h":"Pooled · 32 ticks", "w256-h32-entity-s101-4h":"Entity attention · 4h",
        "w256-h32-entity-s101-4h-loose-weapons":"Loose weapons hidden",
        "w256-h32-entity-s101-4h-opponent-buttons":"Opponent buttons hidden",
        "w256-h32-entity-s101-6h":"Ordinary imitation · 6h", "w256-h32-entity-s101-8h":"Ordinary imitation · 8h",
        "w256-h32-entity-s101-success-4h":"Success-weighted · 4h", "chosen-reference":"Chosen reference"}


def key(r):
    return r["setup_id"], int(r["policy_slot"])


def write(name, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def batches(paths):
    for p in sorted(paths):
        batch = json.loads(p.read_bytes())
        for row in batch["matches"]:
            assert row["complete"] and row["benchmark_valid"]
            yield dict(row, arm=batch["arm"])


def metrics(rows):
    dealt = np.array([r["damage_dealt"] for r in rows])
    taken = np.array([r["damage_taken"] for r in rows])
    minutes = sum(r["seconds"] for r in rows)/60
    return dict(games=len(rows), points=sum(r["match_points"] for r in rows),
                damage_dealt=dealt.mean(), damage_taken=taken.mean(), net_damage=(dealt-taken).mean(),
                damage_dealt_per_minute=dealt.sum()/minutes, damage_taken_per_minute=taken.sum()/minutes,
                net_damage_per_minute=(dealt-taken).sum()/minutes)


def build():
    frozen = {key(r):r for r in FROZEN}
    pilot = json.loads((RUNS/"size-pilot-20261115/comparison/validated-games.json").read_bytes())
    width = list(batches((RUNS/"size-confirmation-v2-20261117/sandbox-50-fresh").glob("*/result.json")))
    assert len(width)==1050 and len(pilot)==2800
    suite = [r for r in width if key(r) in frozen]
    for name in ("history-32-20261124","entity-32-20261124","loose-weapons-32-20261125","opponent-buttons-32-20261125",
                 "imitation-6h-20261125","imitation-8h-20261125","success-weighted-20261126"):
        suite.extend(batches((RUNS/name).glob("diagnostics/*/result.json")))
    expected = {}
    for source in ("history-20261124","entity-20261124","inputs-20261125","imitation-20261125","success-weighted-20261126","width-20261120"):
        with (FIG/source/"matches.csv").open() as f:
            for r in csv.DictReader(f):
                expected[r["arm"],key(r)]=float(r["match_points"])
    for r in width + suite:
        assert r["match_points"]==expected[r["arm"],key(r)]
    ref = {key(r):r for r in suite if r["arm"]=="w256-h32-entity-s101-4h"}
    assert len(ref)==70
    for games,phase in ((32,"eval"),(128,"eval128"),(256,"eval256"),(512,"eval512"),(1024,"eval1024"),(2048,"eval2048")):
        folders = sorted((RUNS/"ppo-bots-20261128").glob(phase+"-*/diagnostics/*/result.json"))
        if len(folders)<9:
            continue
        rows=list(batches(folders))
        assert len(rows)==70 and set(map(key,rows))==set(frozen)
        for row in rows:
            row["arm"]=f"PPO · {games} games"
        suite.extend(rows)
    records,summary,paired=[],[],[]
    for label,rows,n in [("Size pilot",pilot,700),("Width confirmation",width,350),("Shared development",suite,70)]:
        groups=defaultdict(list)
        for r in rows:
            groups[r["arm"]].append(r)
            records.append(dict(suite=label,arm=r["arm"],setup_id=r["setup_id"],slot=r["policy_slot"],level=r["level"],
                                seconds=r["seconds"],match_points=r["match_points"],damage_dealt=r["damage_dealt"],
                                damage_taken=r["damage_taken"],net_damage=r["damage_dealt"]-r["damage_taken"]))
        for arm,group in groups.items():
            assert len(group)==len(set(map(key,group)))==n
            if n==70:
                assert all((r["level"],r["seed"])==(frozen[key(r)]["opponent_level"],frozen[key(r)]["seed"]) for r in group)
            for name,levels in [("All",DIFFICULTIES),("Hard through Chosen",(6,7,8)),*[(v,(k,)) for k,v in DIFFICULTIES.items()]]:
                subset=[r for r in group if r["level"] in levels]
                assert len(subset)==n*len(levels)//7
                summary.append(dict(suite=label,arm=arm,opponents=name,**metrics(subset)))
                if n!=70 or name not in ("All","Hard through Chosen"):
                    continue
                rng=np.random.default_rng(101)
                estimates=np.zeros(20000)
                for level in levels:
                    by_setup=defaultdict(list)
                    for r in subset:
                        if r["level"]==level:
                            b=ref[key(r)]
                            by_setup[r["setup_id"]].append((r["damage_dealt"]-r["damage_taken"])-(b["damage_dealt"]-b["damage_taken"]))
                    assert sorted(map(len,by_setup.values()))==[2]*5
                    estimates+=rng.choice([sum(by_setup[s]) for s in sorted(by_setup)],size=(len(estimates),5)).sum(axis=1)
                low,high=np.quantile(estimates/len(subset),[.025,.975])
                base=[ref[key(r)] for r in subset]
                paired.append(dict(arm=arm,opponents=name,net_difference=metrics(subset)["net_damage"]-metrics(base)["net_damage"],
                                   paired_95_low=low,paired_95_high=high))
    write("matches.csv",records)
    write("summary.csv",summary)
    write("paired.csv",paired)
    return summary


def plot(summary):
    arms=[k for k in ARMS if k!="chosen-reference"]+[r["arm"] for r in summary if r["arm"].startswith("PPO") and r["opponents"]=="All"]
    lookup={(r["arm"],r["opponents"]):float(r["net_damage"]) for r in summary if r["suite"]=="Shared development"}
    followup = json.loads((FIG / "chosen-followup-20261201/review.json").read_bytes())
    for n in sorted(map(int, followup["checkpoints"])):
        arm = f"PPO · {n} games"
        if arm not in arms:
            arms.append(arm)
        lookup[arm, "Fresh Chosen"] = followup["comparison"][str(n)]["net_damage"]
    bank = json.loads((FIG / "reopened-bank/review.json").read_bytes())["All"]
    for arm, name in [("w256-h32-entity-s101-4h", "imitation"), ("PPO · 2048 games", "ppo2048"),
                      ("PPO · 4096 games", "ppo4096")]:
        lookup[arm, "Bank"] = bank[name]["means"]["net_damage"]
    opponents = ["All", "Hard through Chosen", "Chosen", "Fresh Chosen", "Bank"]
    grid = np.round([[lookup.get((arm, group), np.nan) for group in opponents] for arm in arms])
    limit = 100 * np.ceil(np.nanmax(np.abs(grid)) / 100)
    labels = [ARMS[arm] if arm in ARMS else f"PPO · {int(arm.split()[2]):,} games" for arm in arms]
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    fig.subplots_adjust(left=.28, right=.98, top=.84, bottom=.03)
    heat(ax, "Mean net damage per game", grid,
         ["All seven\n70 games", "Hard–Chosen\n30 games", "Chosen\n10 games", "Fresh Chosen\n100 games",
          "All seven\n700 games"],
         labels, cmap=DIVERGING, low=-limit, high=limit, signed=True)
    ax.axvline(2.5, color="white", linewidth=5)
    fig.savefig(OUT/"net-damage.png")
    plt.close(fig)


if __name__=="__main__":
    # --plot redraws the figure from the published summary without reading game files.
    if "--plot" in sys.argv:
        with (OUT/"summary.csv").open() as source:
            plot(list(csv.DictReader(source)))
    else:
        plot(build())
