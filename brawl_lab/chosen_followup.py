"""Compare both checkpoints on the 50 new Chosen setups, resampling both slots together."""
import numpy as np


def compare(arms, schedule):
    def key(row):
        return row["setup_id"],row["policy_slot"]
    keys = [key(r) for r in schedule]
    if len(keys)!=100 or len(set(keys))!=100 or any(e["opponent_level"]!=8 for e in schedule):
        raise ValueError("Expected 100 distinct Chosen fixtures")
    setups=sorted({s for s,_ in keys})
    if len(setups)!=50 or set(keys)!={(s,i) for s in setups for i in (0,1)}:
        raise ValueError("Expected both slots for each setup")
    metrics=("win_rate","match_points_per_game","damage_dealt","damage_taken","net_damage","stock_margin")
    arrays={}
    result={}
    for games in (2048,4096):
        rows=arms[games]
        by_key={key(r):r for r in rows}
        if len(rows)!=100 or set(by_key)!=set(keys) or any(r["level"]!=8 for r in rows):
            raise ValueError("Incomplete Chosen evaluation")
        values=[]
        for setup in setups:
            sides=[]
            for slot in (0,1):
                r=by_key[setup,slot]
                d,t=r["damage_dealt"],r["damage_taken"]
                sides.append([r["outcome"]=="win",r["match_points"],d,t,d-t,r["stocks_taken"]-r["stocks_lost"]])
            values.append(sides)
        arrays[games]=np.array(values,dtype=float).mean(axis=1)
        result[str(games)]=dict(zip(metrics,arrays[games].mean(axis=0).tolist()))
        result[str(games)]["outcomes"]={outcome:sum(r["outcome"]==outcome for r in rows) for outcome in ("win","draw","loss")}
    diffs=arrays[4096]-arrays[2048]
    draws=np.random.default_rng(101).integers(0,50,size=(50000,50))
    lo,hi=np.quantile(diffs[draws].mean(axis=1),[.025,.975],axis=0)
    result["paired"]={m:dict(difference=float(d),low=float(l),high=float(h)) for m,d,l,h in zip(metrics,diffs.mean(axis=0),lo,hi)}
    return result
