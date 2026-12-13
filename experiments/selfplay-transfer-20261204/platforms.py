"""Compare fresh Dummy recordings after the transfer audit. Uses the original estimated floor heights."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "runs" / HERE.name
FIGURES = ROOT / "docs/figures"
sys.path[:0] = [str(ROOT), str(FIGURES)]
from brawl_lab.state_render import load

ARMS = ("ppo4096", "selfplay")


def read(path):
    return json.loads(path.read_bytes())


def floors():
    estimates = {}
    with (FIGURES / "dummy-20261204/lives.csv").open() as stream:
        for r in csv.DictReader(stream):
            y = round((float(r["dummy_y"]) + int(r["height"])) / 50) * 50
            assert estimates.setdefault(r["stage"], y) == y
    return estimates


def opportunities(path, slot, floor_y):
    h, raw = load(path)
    start = h["result"]["match_start"]
    end = h["result"]["end_time"] or raw["t"][-1]
    raw = raw[(raw["t"] >= start) & (raw["t"] <= end)]
    t = (raw["t"].astype("int64") - start) / 1000
    dummy = h["entity_ids"][1-slot]
    prefix = f"e{dummy}_"
    aliases = h["layout"]["aliases"]
    x, y, damage, life, buttons = (raw[prefix + aliases[k]] for k in ("x","y","damage","life_state","input_mask"))
    assert not (buttons.astype(int) & 1023).any()
    hit = np.diff(damage, prepend=damage[0]) > 0
    ends = [(k["t"]-start)/1000 for k in h["result"]["kos"] if k["id"] == dummy]
    begin = 0
    for i, limit in enumerate([*ends, None], 1):
        active = (life == 0) & (t >= begin) & ((t < limit) if limit is not None else True)
        if not active.any():
            break
        first = t[active][0]
        hits = t[hit & (t >= first) & ((t <= limit) if limit is not None else True)]
        stop = float(hits[0]) if len(hits) else float(limit if limit is not None else t[-1])
        before = active & (t < stop)
        if not before.any():
            before = active & (t == first)
        yield dict(life=i, first=float(first), stop=stop, wait=stop-first, hit=bool(len(hits)),
                   taken=limit is not None, x=float(np.nanmedian(x[before])), y=float(np.nanmedian(y[before])),
                   height=floor_y-float(np.nanmedian(y[before])))
        if limit is not None:
            begin = limit


def main():
    if not (RUN / "review.json").exists():
        raise RuntimeError("Complete the frozen fixture audit before drawing this panel")
    plan = read(HERE / "schedule.json")["suites"]["dummy"]
    estimates = floors()
    arms = {}
    for arm in ARMS:
        sampled = arms[arm] = {}
        for f in sorted((RUN/f"dummy-{arm}/games").glob("final-*/diagnostics/rolling/*/accepted.json")):
            r = read(f)["row"]
            path = f.parent/"matches"/r["file"]
            slot = r["policy_slot"]
            assert read(path)["config"]["entry"] in plan
            for life in opportunities(path,slot,estimates[r["stage"]]):
                key = (r["setup_id"],slot,life["life"])
                assert key not in sampled
                sampled[key] = dict(**life, path=str(path.relative_to(ROOT)), stage=r["stage"])
        assert len({k[:2] for k in sampled}) == 20
    result = {}
    for arm, samples in arms.items():
        high = [v for v in samples.values() if v["height"]>=400]
        result[arm] = dict(games=20,total_lives=len(samples),high_lives=len(high),
                           games_with_high=len({k[:2] for k,v in samples.items() if v["height"]>=400}),
                           high_hit=sum(v["hit"] for v in high), high_taken=sum(v["taken"] for v in high))
    # First fixture in frozen lexical order where both policies encountered the same upper resting spot.
    # A fixed first window avoids selecting for a score or for a large difference between policies.
    common = []
    for key in sorted(arms["ppo4096"].keys() & arms["selfplay"].keys()):
        a,b = (arms[arm][key] for arm in ARMS)
        if key[2]>1 and min(a["height"],b["height"])>=400 and abs(a["x"]-b["x"])<=100 and abs(a["y"]-b["y"])<=50:
            common.append(key)
    result["matched_high_lives"] = len(common)
    if common:
        spec = importlib.util.spec_from_file_location("fight_paths",FIGURES/"fight-paths/build.py")
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)
        plot.GEO.update(read(ROOT/"data/state/stage_geometry.json"))
        key = common[0]
        stage = arms["ppo4096"][key]["stage"]
        both = []
        for arm in ARMS:
            r = arms[arm][key]
            h,raw,t = plot.recorded(ROOT/r["path"])
            window = (t>=r["first"]) & (t<min(r["first"]+8,r["stop"]+0.0001))
            xy = plot.trace(h,raw,h["entity_ids"][key[1]],window)[window]
            target = plot.trace(h,raw,h["entity_ids"][1-key[1]],window)[window]
            both.append((xy,target))
        view = plot.bounds([p for pair in both for p in pair],stage)
        fig, axes = plot.plt.subplots(1,2,figsize=(8,2.6))
        for arm,ax,color,label,(xy,target) in zip(ARMS,axes,(plot.GRAY_DARK,plot.BLUE),
                                                   ("PPO 4,096","After 256 self-play games"),both):
            r = arms[arm][key]
            plot.stage(ax,stage)
            plot.route(ax,xy,color)
            ax.plot(*target.T,lw=1,color="#bb7544")
            target = target[np.isfinite(target).all(axis=1)]
            if len(target):
                ax.scatter(*target[-1],s=24,marker="D",facecolor="white",edgecolor="#bb7544",zorder=5)
            ax.set(xlim=view[0],ylim=view[1])
            ax.set_title(label+f"\n{min(8,r['wait']):.1f} s shown",loc="left",fontsize=11)
        fig.tight_layout()
        fig.savefig(RUN/"matched-dummy-path.png",dpi=200)
        plot.plt.close(fig)
        result["example"] = dict(setup=key[0],slot=key[1],life=key[2],stage=stage,
                                 arms={arm:arms[arm][key] for arm in ARMS})
    (RUN/"platform-review.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
