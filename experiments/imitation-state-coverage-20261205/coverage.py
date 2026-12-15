"""Estimate state coverage from the imitation policy's fixed test games and expert demonstrations."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"runs/imitation-state-coverage-20261205"
DATA = ROOT/"experiments/size-pilot-20261115"
BOOTSTRAP_SAMPLES = 50_000
SHARES = ("rare_fraction", "rare_exposure", "common_exposure", "rare_losses", "common_losses", "below_edge_moving_out")
SHAPE = (4,5,3,4,2)
CELLS = int(np.prod(SHAPE))
EDGES = ([.10,.20,.32],[.25,.40,.55,.70],[-8,8],[.05,.15,.30],[.5])


def read(path):
    return json.loads(path.read_bytes())


def stable(s):
    return hashlib.sha256(s.encode()).digest()


def norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def expert_index():
    spec=read(DATA/"data-contract.json")
    manifest=read(ROOT/"data/state/collector-v3-manifest.json")
    by_name={Path(r["file"]).name:r for r in manifest["matches"]}
    result=defaultdict(list)
    for r in spec["matches"]:
        if r["split"] not in ("train","test"):
            continue
        name=r["name"]
        meta=by_name[name]
        assert meta["split"]==r["split"]
        views=r["views"]
        view=views[stable(name)[0]%len(views)]
        assert r["levels"][view]==8
        key=(norm(meta["stage"]),r["levels"][1-view],view)
        result[key,r["split"]].append((ROOT/meta["file"],view,r["sha256"],None))
    for key,items in result.items():
        items.sort(key=lambda item:stable(item[0].name))
    return result


def policies(study="final-test-20261130", arm="imitation",
             checkpoint="b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"):
    pairs=defaultdict(dict)
    for f in sorted((ROOT/"runs"/study).glob(f"block-*/{arm}/final-*/diagnostics/rolling/*/accepted.json")):
        receipt=read(f)
        assert receipt["checkpoint"]==checkpoint
        r=receipt["row"];v=r["policy_slot"]
        assert r["complete"] and r["benchmark_valid"] and r["applied_match"]==1
        p=f.parent/"parity-recordings"/Path(r["file"]).with_suffix(".npz")
        assert v not in pairs[r["setup_id"]]
        pairs[r["setup_id"]][v]=(p,v,None,r)
    assert len(pairs)==350 and all(set(d)=={0,1} for d in pairs.values())
    return pairs


def sample(item):
    path,v,expected,row=item
    if expected and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Source hash changed: {path}")
    with np.load(path,allow_pickle=False) as z:
        r=json.loads(str(z["report"]))
        stage=norm(r["stage"])
        order=sorted(r["entities"],key=int)
        key=(stage,int(r["difficulty"][order[1-v]]),v)
        if row:
            header=read(path.parent.parent/"matches"/row["file"])
            assert r["seed"]==header["seed"] and header["config"]["forced_seed"]==row["seed"]
            assert list(map(int,order))==header["entity_ids"] and key[1:]==(row["level"],row["policy_slot"])
        assert tuple(z["fields"])==("x","y","vx","vy","damage","life_state","input_mask","replay_input_mask","stocks")
        states=z["state"]
        raw=z["raw"][...,list(z["raw_fields"]).index("E:_-k4T")]
        idx=np.arange(0,len(states),16)
        valid=np.isin(states[idx,:,5],[0,5,6]).all(axis=1)&np.isfinite(states[idx,:,:6]).all(axis=(1,2))&np.isfinite(raw[idx,v])
        idx=idx[valid]
        assert len(idx)>0 and np.all(np.diff(z["t_ms"])==16)
        x,y,vx,vy=states[idx,v,:4].T
        left,top,width,height=r["level_rects"]["_-A5B"]
        assert min(width,height)>0
        features=(np.abs((x-left)/width-.5),(y-top)/height,vy,np.abs(x-states[idx,1-v,0])/width,raw[idx,v])
        bins=np.ravel_multi_index([np.digitize(col,edge) for col,edge in zip(features,EDGES)],SHAPE)
        counts=np.bincount(bins,minlength=CELLS)
        end=np.minimum(idx+125,len(states)-1)
        loss=states[end,v,8]<states[idx,v,8]
        observed=loss|(idx+125<len(states))
        exposure=np.bincount(bins[observed],minlength=CELLS)
        events=np.bincount(bins[loss],minlength=CELLS)
        ledge=None
        if stage=="smallbrawlhaven":
            # Hard floor of Small Brawlhaven, also fixed by the source geometry check below.
            ledge=float(np.mean((y>1850)&(((x<540)&(vx<0))|((x>2240)&(vx>0)))))
        return dict(key=key,name=path.name,hero=r["entities"][order[v]],bins=counts,exposure=exposure,events=events,ledge=ledge)


def rare_bins(ref):
    prob=np.mean([z["bins"]/z["bins"].sum() for z in ref],axis=0)
    ordered=np.sort(prob)
    threshold=ordered[np.searchsorted(np.cumsum(ordered),.05)]
    return prob<=threshold, threshold


def shares(z,rare):
    n=z["bins"].sum()
    return np.array([z["bins"][rare].sum()/n,z["exposure"][rare].sum()/n,z["exposure"][~rare].sum()/n,
                     z["events"][rare].sum()/n,z["events"][~rare].sum()/n,z["ledge"] or 0.])


def stats(a):
    rare,risk_exp,common_exp,risk_events,common_events,ledge=a.T
    return np.array([rare,risk_events/risk_exp,common_events/common_exp,ledge]).T


def summarize(keys,groups,seed):
    rng=np.random.default_rng(seed)
    trials=BOOTSTRAP_SAMPLES
    paired = len(groups[keys[0]]) == 3
    arms = 3 if paired else 2
    sampled=np.zeros((arms,trials,6));means=np.zeros((arms,6));n=0
    for label in keys:
        a,b=groups[label][:2]  # policy: paired setups x slots; expert: independent held-out games per slot
        size=len(a);n+=size
        ix=rng.integers(size,size=(trials,size))
        # Both policies use the very same setup draws, with the two fighter slots kept together.
        for j in ([0,2] if paired else [0]):
            pairmean=groups[label][j].mean(axis=1)
            means[j]+=pairmean.sum(axis=0)
            sampled[j]+=pairmean[ix].sum(axis=1)
        for v in (0,1):
            x=b[v]; means[1]+=size*x.mean(axis=0)/2
            sampled[1]+=size*x[rng.integers(len(x),size=(trials,len(x)))].mean(axis=1)/2
    obs=stats(means/n);boot=[stats(values/n) for values in sampled]
    out={"setups":n,"imitation_games":2*n}
    results=[("imitation",obs[0],boot[0]),("expert",obs[1],boot[1]),("difference",obs[0]-obs[1],boot[0]-boot[1])]
    if paired:
        out["ppo4096_games"]=2*n
        results.extend([("ppo4096",obs[2],boot[2]),
                        ("ppo_minus_imitation",obs[2]-obs[0],boot[2]-boot[0]),
                        ("ppo_minus_expert",obs[2]-obs[1],boot[2]-boot[1])])
    for label,a,b in results:
        out[label]={col:[float(v) for v in (a[i],*np.quantile(b[:,i],[.025,.975]))]
                    for i,col in enumerate(["rare_fraction","loss_within_2s_if_rare","loss_within_2s_if_common","below_edge_moving_out"])}
        if label in ("imitation","expert","ppo4096"):
            d=b[:,1]-b[:,2]
            out[label]["rare_minus_common_loss_risk"]=[float(a[1]-a[2]),*map(float,np.quantile(d,[.025,.975]))]
        if any(k[0]!="smallbrawlhaven" for k in keys):
            out[label].pop("below_edge_moving_out")
    return out


def estimates(groups):
    levels=sorted({k[1] for k in groups})
    return {
        "overall":summarize(sorted(groups),groups,111),
        "by_difficulty":{str(l):summarize([k for k in sorted(groups) if k[1]==l],groups,111+l) for l in levels},
        "small_brawlhaven":summarize([k for k in sorted(groups) if k[0]=="smallbrawlhaven"],groups,222),
    }


def verify():
    """Repeat the matched analysis from the per-game fractions alone."""
    directory = ROOT / "analysis/results/state-coverage"
    pairs = defaultdict(lambda: defaultdict(dict))
    experts = defaultdict(lambda: [[], []])
    with (directory / "game-coverage.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["stage"], int(row["level"])
            slot = int(row["slot"])
            values = [float(row[k]) for k in SHARES]
            if row["arm"] == "expert":
                experts[group][slot].append(values)
            elif row["arm"] == "imitation" and slot not in pairs[group][row["setup"]]:
                pairs[group][row["setup"]][slot] = values
            else:
                raise ValueError(f"Unexpected game {row['name']}")

    groups = {}
    for key, setups in pairs.items():
        policy = np.array([[slots[0], slots[1]] for _, slots in sorted(setups.items())])
        groups[key] = policy, [np.array(slot) for slot in experts[key]]
    stored = read(directory / "review.json")
    if stored["bootstrap_samples"] != BOOTSTRAP_SAMPLES:
        raise ValueError("Bootstrap sample count changed")
    for name, result in estimates(groups).items():
        if result != stored[name]:
            raise ValueError(f"Could not reproduce {name}")
    print(f"Verified state coverage with {BOOTSTRAP_SAMPLES:,} resamples.")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    geo=read(ROOT/"data/state/stage_geometry.json")["SmallBrawlhaven"]["collisions"]
    assert any(c["type"]=="HardCollision" and c["y1"]==c["y2"]==1850 and {c["x1"],c["x2"]}=={540,2240} for c in geo)
    index=expert_index()
    by_stage=defaultdict(list);excluded=defaultdict(int)
    pairs=policies()
    # Obtain the game display name from its packed recording, rather than the stage's internal ID.
    for setup,slots in sorted(pairs.items()):
        p=slots[0][0]
        with np.load(p) as z:
            stage=norm(json.loads(str(z["report"]))["stage"])
        level=slots[0][3]["level"]
        if not all(len(index[(stage,level,v),"train"])>=10 and len(index[(stage,level,v),"test"])>=2 for v in (0,1)):
            excluded[level]+=1;continue
        by_stage[stage,level].append((setup,slots))
    groups={};rows=[];train_ids=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (stage,level),fixtures in sorted(by_stage.items()):
            by_slot=[];expert=[]
            for v in (0,1):
                key=(stage,level,v)
                ref=list(pool.map(sample,index[key,"train"][:40]))
                assert all(z["key"]==key for z in ref)
                rare,threshold=rare_bins(ref)
                train_ids.extend((z["name"],stage,level,v) for z in ref)
                for arm,items,names,target in [("expert",index[key,"test"],None,expert),("imitation",[s[v] for _,s in fixtures],[name for name,_ in fixtures],by_slot)]:
                    values=[]
                    for j,z in enumerate(pool.map(sample,items)):
                        assert z["key"]==key
                        a=shares(z,rare);values.append(a)
                        rows.append(dict(arm=arm,stage=stage,level=level,slot=v,name=z["name"],hero=z["hero"],setup=names[j] if names else "",
                                         samples=int(z["bins"].sum()),train_cutoff=threshold,**dict(zip(SHARES,a))))
                    target.append(np.stack(values))
            groups[stage,level]=(np.stack(by_slot,axis=1),expert)
    result={"protocol":"protocol.md","bootstrap_samples":BOOTSTRAP_SAMPLES,"reference_games":len(train_ids),"expert_games":sum(r["arm"]=="expert" for r in rows),
            "excluded_setups_by_level":dict(excluded),"samples":{k:sum(r["samples"] for r in rows if r["arm"]==k) for k in ["expert","imitation"]},
            **estimates(groups)}
    with (OUT/"game-coverage.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)
    with (OUT/"training-reference.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["name","stage","level","slot"]);w.writerows(train_ids)
    (OUT/"review.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("by_difficulty","small_brawlhaven")},indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Use the included table instead of private recordings.")
    if parser.parse_args().verify:
        verify()
    else:
        main()
