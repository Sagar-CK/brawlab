"""Draw recorded approaches and knockout sequences. Reads local archives and runs no games.

uv run --no-project --with numpy --with matplotlib python docs/figures/fight-paths/build.py
"""
import csv
import hashlib
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
from brawl_lab.state_render import load
from style import BLUE, GRAY, INK, MUTED, plt

RUNS = ROOT / "runs"
GEO = json.loads((HERE / "surfaces.json").read_bytes())
FLOOR = "#bcc5cb"
GRAY_DARK = "#697783"
WINDOW = 6


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accepted(root, pattern, level):
    for receipt in sorted(root.glob(pattern)):
        r = read(receipt)["row"]
        if r["level"] != level:
            continue
        if not (r["complete"] and r["benchmark_valid"] and r["applied_match"] == 1):
            raise ValueError(str(receipt))
        yield (r["setup_id"], r["policy_slot"]), receipt.parent/"matches"/r["file"]


def recorded(path):
    h, raw = load(path)
    start = h["result"]["match_start"]
    end = h["result"]["end_time"] or raw["t"][-1]
    raw = raw[(raw["t"] >= start) & (raw["t"] <= end)]
    return h, raw, (raw["t"].astype(float) - start) / 1000


def values(h, raw, entity, key):
    return raw[f"e{entity}_{h['layout']['aliases'][key]}"]


def trace(h, raw, entity, mask):
    x, y = [values(h, raw, entity, key).astype(float) for key in ("x", "y")]
    visible = mask & (values(h, raw, entity, "life_state") == 0) & np.isfinite(x) & np.isfinite(y)
    coords = np.stack([x, y], axis=1)
    coords[~visible] = np.nan
    return coords


def evidence(path):
    return {"header": str(path.relative_to(ROOT)), "header_sha256": digest(path),
            "raw_sha256": digest(path.with_suffix(".bin.z"))}


def stage(ax, name):
    for c in GEO[name]["collisions"]:
        if c["type"] not in ("HardCollision", "SoftCollision"):
            continue
        ax.plot([c["x1"], c["x2"]], [c["y1"], c["y2"]], color=FLOOR, alpha=.86,
                lw=1.15 if c["type"] == "HardCollision" else .85, zorder=0, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.set_axis_off()


def bounds(paths, name):
    # Keep the upper surfaces and every recorded point. Omit underground collision walls from framing.
    seg = [c for c in GEO[name]["collisions"] if c["type"] in ("HardCollision", "SoftCollision") and c["y1"]==c["y2"]]
    pts = np.concatenate([p[np.isfinite(p).all(1)] for p in paths], axis=0)
    floor = min(max(pts[:, 1]) + 160, max(c["y1"] for c in seg))
    surfaces = [[c[x], c[y]] for c in seg if c["y1"]<=floor for x,y in (("x1","y1"),("x2","y2"))]
    if surfaces:
        pts = np.vstack([pts, surfaces])
    lo, hi = pts.min(0), pts.max(0)
    dx = max(130, (hi[0]-lo[0])*.07)
    return ((lo[0]-dx, hi[0]+dx), (hi[1]+150, lo[1]-220))


def route(ax, path, color, end=None):
    ok = np.flatnonzero(np.isfinite(path).all(1))
    if not len(ok):
        return
    ax.plot(*path.T, color=color, alpha=.86, lw=1.1, solid_capstyle="round")
    ax.scatter(*path[ok[0]], s=18, facecolor="white", edgecolor=color, lw=1.1, zorder=4)
    ax.scatter(*(path[ok[-1]] if end is None else end), s=18, facecolor=color, edgecolor="white", lw=.5, zorder=5)


def first_hit(path, slot):
    h, raw, t = recorded(path)
    fighter, dummy = [h["entity_ids"][i] for i in (slot, 1-slot)]
    if (values(h, raw, dummy, "input_mask").astype(int) & 1023).any():
        raise ValueError("Dummy entered a control")
    ko = next(((k["t"]-h["result"]["match_start"])/1000 for k in h["result"]["kos"] if k["id"]==dummy), t[-1])
    dmg = values(h, raw, dummy, "damage").astype(float)
    hits = np.flatnonzero((np.diff(dmg, prepend=dmg[0]) > 0) & (t <= ko))
    if not len(hits):
        raise ValueError("Censored opening in matched sample")
    idx = hits[0]
    p = trace(h, raw, fighter, t <= t[idx])[:idx+1]
    target = np.array([values(h, raw, dummy, k)[idx-1] for k in ("x","y")],float)
    dist = float(np.nansum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    return dict(path=p, seconds=float(t[idx]), distance=dist, target=target)


def draw_dummy(selected):
    fig, axes = plt.subplots(2,2,figsize=(8.5,4.65))
    fig.subplots_adjust(left=.045, right=.985, top=.83, bottom=.04, hspace=.47, wspace=.12)
    for j, (name, col) in enumerate([("Built-in Chosen", INK), ("PPO after 4,096 games", BLUE)]):
        fig.text(.05+.484*j,.94,name,fontsize=14,weight="bold",color=col)
    for i, sample in enumerate(selected):
        name = sample["stage"]
        paths = sample["paths"]
        view = bounds([v["path"] for v in paths]+[v["target"][None] for v in paths],name)
        for j, (ax, data, c) in enumerate(zip(axes[i],paths,(INK,BLUE))):
            stage(ax,name)
            route(ax,data["path"],c)
            ax.scatter(*data["target"],marker="D",s=25,facecolor="white",edgecolor="#c86a32",lw=1.4,zorder=6)
            ax.set(xlim=view[0],ylim=view[1])
            x=.05+.484*j
            y=(.845,.435)[i]
            fig.text(x,y,f"{data['seconds']:.1f} s to first hit",fontsize=11.5,color=INK)
            fig.text(x,y-.039,f"{name.removeprefix('Small')}  ·  slot {sample['key'][1]+1}",fontsize=8.5,color=MUTED)
    save(fig,"dummy-approaches")


def dummy():
    ppo = dict(accepted(RUNS/"ppo4096-dev-20261204", "ppo4096/final-*/diagnostics/rolling/*/accepted.json", 1))
    refs = {}
    for f in sorted((RUNS/"size-pilot-20261115/comparison/batches").glob("*chosen-reference/matches/*.json")):
        h = read(f)
        e = h.get("config", {}).get("entry") or {}
        key = e.get("setup_id"), e.get("policy_slot")
        if key in ppo and h.get("result", {}).get("reason") in ("game_over","time_limit") and key not in refs:
            refs[key] = f
    if len(ppo)!=10 or refs.keys()!=ppo.keys():
        raise ValueError("Missing matched Dummy recordings")
    pairs = []
    for key, f in sorted(ppo.items()):
        e = read(f)["config"]["entry"]
        if read(refs[key])["config"]["entry"] != e:
            raise ValueError("Reference fixture differs")
        paths = [first_hit(p, key[1]) for p in (refs[key],f)]
        pairs.append(dict(key=key, stage=e["stage"], files=[refs[key],f], paths=paths,
                          difference=paths[1]["distance"] - paths[0]["distance"]))
    pairs.sort(key=lambda p:(p["difference"],p["key"]))
    selected = [pairs[round(q*(len(pairs)-1))] for q in (.25,.75)]
    exported = [{"key":p["key"],"stage":p["stage"],"paths":p["paths"]} for p in selected]
    snapshots["dummy"] = exported
    draw_dummy(exported)

    return [{"setup":p["key"],"stage":p["stage"],"distance_difference":p["difference"],"selected": any(p is s for s in selected),
             "players":[{**evidence(f),"seconds":v["seconds"],"path_world_units":v["distance"]} for f,v in zip(p["files"],p["paths"])]}
            for p in pairs]


def draw_fight(name, segments, pair, timelines):
    viewport=bounds([path for row in segments for clip in row for path in clip],name)
    fig=plt.figure(figsize=(9,4.9))
    for j in range(3):
        fig.text(.067+j*.314,.952,f"Knockout {j+1}",fontsize=12,color=MUTED)
    for i,(r,clips,events) in enumerate(zip(pair,segments,timelines)):
        top=.86-i*.44
        fig.text(.04,top, f"{'Sweep' if i==0 else 'Last-stock win'}   3–{r['stocks_lost']}",fontsize=14,weight="bold",color=INK)
        fig.text(.53,top,f"{r['legend'].title()} vs. {r['opponent_legend'].title()}",fontsize=10,color=MUTED)
        for j, both in enumerate(clips):
            ax=fig.add_axes([.038+j*.315,top-.25,.295,.225])
            stage(ax,name)
            route(ax,both[1],GRAY_DARK)
            route(ax,both[0],BLUE)
            ax.set(xlim=viewport[0],ylim=viewport[1])
        ax=fig.add_axes([.05,top-.34,.88,.067])
        limit=max(float(x["seconds"]) for x in pair)
        ax.set(xlim=(-5,limit*1.08),ylim=(-1,1))
        ax.hlines(0,0,float(r["seconds"]),color=FLOOR,lw=1)
        for second,opponent in events:
            ax.scatter(second,.25 if opponent else -.25,s=21,color=BLUE if opponent else GRAY_DARK,zorder=4)
        ax.text(-1,0,"0 s",ha="right",va="center",fontsize=8,color=MUTED)
        ax.text(float(r["seconds"])+3,0,f"{float(r['seconds']):.0f} s",va="center",fontsize=8,color=MUTED)
        ax.axis("off")
    save(fig,"chosen-fights")


def fight():
    archive = RUNS/"ppo4096-bank-followup-20261202"
    paths = dict(accepted(archive,"block-*/ppo4096/final-*/diagnostics/rolling/*/accepted.json",8))
    rows = []
    for (setup, slot), p in paths.items():
        row = read(p.parent.parent / "accepted.json")["row"].copy()
        row.update(legend=row["legends"][slot], opponent_legend=row["legends"][1-slot])
        rows.append(row)
    setups = defaultdict(list)
    for r in rows:
        setups[r["setup_id"]].append(r)
    if len(rows)!=100 or len(setups)!=50 or len(paths)!=100:
        raise ValueError("Incomplete Chosen bank")
    contrasts = [rs for key,rs in sorted(setups.items())
                 if all(r["outcome"]=="win" for r in rs) and sorted(int(r["stocks_lost"]) for r in rs)==[0,2]]
    # Pick the middle observed change in game length, with stable setup ordering for ties.
    contrasts.sort(key=lambda rs: abs(float(rs[0]["seconds"])-float(rs[1]["seconds"])))
    pair = sorted(contrasts[(len(contrasts)-1)//2],key=lambda r:int(r["stocks_lost"]))
    if {r["policy_slot"] for r in pair}!={0,1}:
        raise ValueError("Slots must swap")
    name=pair[0]["stage"]
    segments=[]
    timelines=[]
    records=[]
    for r in pair:
        slot=int(r["policy_slot"])
        p=paths[r["setup_id"],slot]
        h, raw, t=recorded(p)
        if h["config"]["entry"]["stage"]!=name:
            raise ValueError("Stages differ")
        fighters=[h["entity_ids"][k] for k in (slot,1-slot)]
        events=[((k["t"]-h["result"]["match_start"])/1000,k["id"]==fighters[1]) for k in h["result"]["kos"]]
        ends=[s for s, opponent in events if opponent]
        if len(ends)!=3 or sum(not opponent for _,opponent in events)!=int(r["stocks_lost"]):
            raise ValueError("Raw KOs disagree with quoted score")
        clips=[]
        for end in ends:
            visible=(t>=end-WINDOW)&(t<=end)
            clips.append([trace(h,raw,e,visible)[visible] for e in fighters])
        segments.append(clips)
        timelines.append(events)
        records.append({**evidence(p),"slot":slot,"policy_legend":r["legend"],"opponent":r["opponent_legend"],
                        "seconds":float(r["seconds"]),"knockouts":events})
    pair_labels = [{k:r[k] for k in ("legend","opponent_legend","stocks_lost","seconds")} for r in pair]
    snapshots["fight"] = [name,segments,pair_labels,timelines]
    draw_fight(name,segments,pair_labels,timelines)

    return dict(qualifying_setups=len(contrasts), selected=pair[0]["setup_id"], stage=name, games=records)


def draw_respawn(name, clips, ranges):
    view=bounds([p for row in clips for x,y,_ in row for p in (x,y)],name)
    fig=plt.figure(figsize=(9,4.2))
    for i,((start,end),row) in enumerate(zip(ranges,clips)):
        top=.90-i*.48
        txt=(f"Opening life     First hit at {end-start:.0f} s" if i==0
             else f"After respawn     No hit for {end-start:.0f} s")
        fig.text(.04,top,txt,fontsize=14,color=INK)
        for j,(x,y,local) in enumerate(row):
            ax=fig.add_axes([.035+j*.32,top-.36,.30,.26])
            stage(ax,name)
            route(ax,x,BLUE)
            yy=y[np.isfinite(y).all(1)]
            if len(yy):
                ax.plot(*y.T,color="#bd6c3a",alpha=.7,lw=1)
                ax.scatter(*yy[-1],marker="D",s=23,facecolor="white",edgecolor="#bd6c3a",lw=1.3,zorder=6)
            ax.set(xlim=view[0],ylim=view[1])
            fig.text(.052+j*.32,top-.078,f"{local:.0f}–{local+WINDOW:.0f} s",fontsize=9,color=MUTED)
    save(fig,"dummy-respawn")


def respawn():
    with (HERE/"dummy-lives.csv").open() as stream:
        lives = [r for r in csv.DictReader(stream) if r["arm"]=="ppo4096"]
    games = defaultdict(dict)
    for r in lives:
        games[r["setup_id"],int(r["slot"])][int(r["life"])] = r
    cases = []
    for key, stocks in games.items():
        a, b = stocks.get(1), stocks.get(2)
        if (a and b and abs(float(a["height"]))<100 and int(a["hit"]) and int(a["taken"])
                and float(b["height"])>=400 and not int(b["hit"])):
            cases.append((key,a,b))
    stages = defaultdict(list)
    for case in cases:
        stages[case[1]["stage"]].append(case)
    name = min(stages,key=lambda n:(-len(stages[n]),n))
    ordered = sorted(stages[name],key=lambda c:(float(c[2]["wait_s"]),c[0]))
    key,a,b = ordered[(len(ordered)-1)//2]
    path = dict(accepted(RUNS/"ppo4096-bank-followup-20261202",
                         "block-*/ppo4096/final-*/diagnostics/rolling/*/accepted.json",1))[key]
    h,raw,t=recorded(path)
    s=key[1]
    own,enemy=[h["entity_ids"][i] for i in (s,1-s)]
    first_ko=next((k["t"]-h["result"]["match_start"])/1000 for k in h["result"]["kos"] if k["id"]==enemy)
    damage=values(h,raw,enemy,"damage").astype(float)
    hit_times=t[np.diff(damage,prepend=damage[0])>0]
    assert hit_times[0]<first_ko and not (hit_times>first_ko).any()
    active=values(h,raw,enemy,"life_state")==0
    ranges=[(t[active][0],hit_times[0]),(t[active & (t>first_ko)][0],t[-1])]
    clips=[]
    for start,end in ranges:
        clips.append([])
        for left in np.linspace(start,end-WINDOW,3):
            mask=(t>=left)&(t<=left+WINDOW+.00001)
            clips[-1].append((trace(h,raw,own,mask)[mask],trace(h,raw,enemy,mask)[mask],left-start))
    snapshots["respawn"] = [name,clips,ranges]
    draw_respawn(name,clips,ranges)

    return {**evidence(path),"setup":key,"stage":name,"matching_games":len(cases),"stage_games":len(ordered),
            "game_outcome":a["outcome"],"times_relative_to_match":ranges,
            "life1_first_hit_s":ranges[0][1]-ranges[0][0],"life2_no_hit_s":ranges[1][1]-ranges[1][0]}


def save(fig,name):
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"{name}.{ext}",dpi=220,facecolor="white")
    plt.close(fig)


def encode(value):
    if isinstance(value, np.ndarray):
        # null breaks a path when a fighter is out of play.
        return {"array":np.where(np.isfinite(value),value,None).tolist()}
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value))


def decode(obj):
    return np.asarray(obj["array"],dtype=float) if set(obj)=={"array"} else obj


if __name__=="__main__":
    archive=HERE/"traces.json.gz"
    if sys.argv[1:]==["--extract"]:
        snapshots={}
        review=dict(dummy=dummy(),chosen=fight(),respawn=respawn())
        (HERE/"selection.json").write_text(json.dumps(review,indent=2)+"\n")
        body=json.dumps(snapshots,default=encode,allow_nan=False,separators=(",",":")).encode()
        archive.write_bytes(gzip.compress(body,mtime=0))
    elif not sys.argv[1:]:
        saved=json.loads(gzip.decompress(archive.read_bytes()),object_hook=decode)
        draw_dummy(saved["dummy"])
        draw_fight(*saved["fight"])
        draw_respawn(*saved["respawn"])
    else:
        raise SystemExit("Use --extract to read the private recordings, or omit it to draw the published traces.")
