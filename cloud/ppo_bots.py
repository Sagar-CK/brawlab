"""PPO training and checkpoint transfer from the offline Boat arenas."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

import modal

from cloud.short_history import image, volume
from cloud.long_imitation import PARENT_MODEL, POLICY_SHA

NAME = "ppo-bots-20261128"
app = modal.App("brawl-lab-ppo-bots-pilot")
curve_app = modal.App("brawl-lab-ppo-bots-256")
long_app = modal.App("brawl-lab-ppo-bots-1024")
continuation_app = modal.App("brawl-lab-ppo-bots-2048")
followup_app = modal.App("brawl-lab-ppo-bots-4096")
study_volume = volume.with_mount_options(sub_path=f"/runs/{NAME}")
ROOT = Path("/vol/runs") / NAME


def read(p):
    return json.loads(p.read_bytes())


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2)+"\n")
    tmp.replace(p)


gpu_options = dict(image=image, volumes={"/vol": volume}, gpu="H100", cpu=4, memory=24576,
                   max_containers=1, timeout=600, retries=0, scaledown_window=2)


@app.function(**gpu_options)
def update_round(n, manifest_sha):
    return update(n, manifest_sha, extension=False)


@curve_app.function(**gpu_options)
def update_continuation(n, manifest_sha):
    return update(n, manifest_sha, extension=True)


@long_app.function(**gpu_options)
def update_long(n, manifest_sha):
    return update(n, manifest_sha, extension=True, long_run=True)


@continuation_app.function(**gpu_options)
def update_2048(n, manifest_sha):
    return update(n, manifest_sha, extension=True, through_2048=True)


@followup_app.function(**gpu_options)
def update_4096(n, manifest_sha):
    return update(n, manifest_sha, extension=True, through_4096=True)


def segment(extension, long_run, through_2048, through_4096=False):
    if through_4096:
        return "through-4096.json", range(257, 513), range(55, 81)
    if through_2048:
        return "through-2048.json", range(129, 257), range(46, 55)
    if long_run:
        return "through-1024.json", range(33, 129), range(28, 46)
    if extension:
        return "extension.json", range(5, 33), range(10, 28)
    return "study.json", range(1, 5), range(1, 10)


def update(n, manifest_sha, *, extension, long_run=False, through_2048=False, through_4096=False):
    from brawl_lab.ppo_v6 import digest
    from brawl_lab.ppo_pilot import train_round
    volume.reload()
    plan, rounds, _ = segment(extension, long_run, through_2048, through_4096)
    if n not in rounds:
        raise ValueError(n)
    settings = read(ROOT / plan)
    folder = ROOT/f"round-{n:02d}"
    marker = folder/"complete.json"
    if marker.exists():
        result = read(marker)
        if result["manifest_sha256"] != manifest_sha or digest(folder/"policy.pt") != result["checkpoint_sha256"]:
            raise ValueError("unexpected previous update")
        return result["checkpoint_sha256"]
    rollouts = folder/"rollouts"
    if digest(rollouts/"manifest.json") != manifest_sha: raise ValueError("changed rollout manifest")
    baseline = PARENT_MODEL/"policy-step-0054573.pt"
    prior = ROOT/f"round-{n-1:02d}"
    parent = prior/"policy.pt" if n > 1 else baseline
    opt = prior/"optimizer.pt" if n > 1 else None
    if (n > 1 and (digest(opt) != read(prior/"complete.json")["optimizer_sha256"] or
                    digest(parent) != read(prior/"complete.json")["checkpoint_sha256"])) or settings["parent_sha256"] != POLICY_SHA:
        raise ValueError("checkpoint chain changed")
    try:
        def record(row):
            write(folder/f"steps/{row['update']:03d}.json",row)
            volume.commit()
        result = train_round(settings,n,parent,baseline,rollouts,folder,opt,record)
        result["call_id"] = modal.current_function_call_id()
        write(marker,result)
        volume.commit()
    except Exception as exc:
        write(folder/"failure.json", dict(error=repr(exc),call_id=modal.current_function_call_id()))
        volume.commit()
        raise
    return result["checkpoint_sha256"]


gateway_options = dict(image=modal.Image.debian_slim(python_version="3.12"), volumes={"/study": study_volume},
                       cpu=0.125, memory=512, max_containers=1, timeout=180, scaledown_window=5,
                       env={"PILOT_TOKEN_SHA": os.environ.get("PILOT_TOKEN_SHA", ""),
                            "PILOT_EXPIRES": os.environ.get("PILOT_EXPIRES", "0")})


@app.function(**gateway_options)
@modal.wsgi_app()
def exchange():
    return gateway(extension=False)


@curve_app.function(**gateway_options)
@modal.wsgi_app()
def exchange_continuation():
    return gateway(extension=True)


@long_app.function(**gateway_options)
@modal.wsgi_app()
def exchange_long():
    return gateway(extension=True, long_run=True)


@continuation_app.function(**gateway_options)
@modal.wsgi_app()
def exchange_2048():
    return gateway(extension=True, through_2048=True)


@followup_app.function(**gateway_options)
@modal.wsgi_app()
def exchange_4096():
    return gateway(extension=True, through_4096=True)


def gateway(*, extension, long_run=False, through_2048=False, through_4096=False):
    plan, rounds, batches = segment(extension, long_run, through_2048, through_4096)
    trainer = update_4096 if through_4096 else update_2048 if through_2048 else update_long if long_run else update_continuation if extension else update_round
    base=Path("/study")
    def application(env, start_response):
        def answer(code, value):
            data=json.dumps(value).encode()
            start_response(code,[("Content-Type","application/json"),("Content-Length",str(len(data)))])
            return [data]
        key=env.get("HTTP_AUTHORIZATION","").removeprefix("Bearer ")
        if not key or not hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(),os.environ["PILOT_TOKEN_SHA"]):
            return answer("403 Forbidden",{})
        if time.time()>int(os.environ["PILOT_EXPIRES"]): return answer("410 Gone",{})
        route=re.fullmatch(r"/(round|eval)/(\d+)/(game-0[0-7]\.npz|manifest\.json|submit|status|weights|scores)",env["PATH_INFO"])
        if not route: return answer("404 Not Found",{})
        kind,num,action=route.groups(); n=int(num)
        if n not in (rounds if kind=="round" else batches): return answer("404 Not Found",{})
        study_volume.reload()
        folder=base/f"{kind}-{n:02d}"
        method=env["REQUEST_METHOD"]
        if method=="PUT" and (kind=="round" and (action.startswith("game-") or action=="manifest.json")
                              or kind=="eval" and action=="scores"):
            path=folder/"rollouts"/action if kind=="round" else folder/"scores.json"
            limit=8*1024**2 if action.endswith("npz") else 65536
            size=int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= limit: return answer("400 Bad Request",{})
            data=env["wsgi.input"].read(size)
            if len(data)!=size: return answer("400 Bad Request",{})
            if hashlib.sha256(data).hexdigest()!=env.get("HTTP_X_SHA256"): return answer("400 Bad Request",{})
            if path.exists():
                if path.read_bytes()!=data: return answer("409 Conflict",{"error":"immutable data differs"})
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(".upload")
                tmp.write_bytes(data);tmp.replace(path);study_volume.commit()
            return answer("200 OK",{"bytes":len(data)})
        if kind!="round":return answer("404 Not Found",{})
        marker=folder/"complete.json"
        if (folder/"failure.json").exists():return answer("409 Conflict",read(folder/"failure.json"))
        if action=="submit" and method=="POST":
            manifest=folder/"rollouts"/"manifest.json"
            study=read(base / plan)
            data=read(manifest)
            games=sorted(data["games"],key=lambda g:g["file"])
            expected=sorted(study["train_rounds"][n-1],key=lambda f:(f["setup_id"],f["policy_slot"]))
            parent=study["parent_sha256"] if n==1 else read(base/f"round-{n-1:02d}/complete.json")["checkpoint_sha256"]
            if data["behavior_sha256"]!=parent or [g["fixture"] for g in games]!=expected:
                return answer("409 Conflict",{"error":"unexpected fixtures or behavior weights"})
            for i,g in enumerate(games):
                path=manifest.parent/f"game-{i:02d}.npz"
                if path.name!=g["file"] or hashlib.sha256(path.read_bytes()).hexdigest()!=g["sha256"]:
                    return answer("409 Conflict",{"error":"rollout does not match its checksum"})
            call=folder/"submission.json"
            if not call.exists() and not marker.exists():
                task=trainer.spawn(n,hashlib.sha256(manifest.read_bytes()).hexdigest())
                write(call,{"call_id":task.object_id,"submitted":time.time()});study_volume.commit()
            return answer("200 OK",{"submitted":True})
        if action=="status" and method=="GET":
            return answer("200 OK",read(marker) if marker.exists() else {"state":"waiting"})
        if action=="weights" and method=="GET" and marker.exists():
            p=folder/"policy.pt"
            start_response("200 OK",[("Content-Type","application/octet-stream"),("Content-Length",str(p.stat().st_size))])
            def blocks():
                with p.open("rb") as f:
                    while chunk:=f.read(1024**2):yield chunk
            return blocks()
        return answer("404 Not Found",{})
    return application


@app.function(image=image,volumes={"/study":study_volume},secrets=[modal.Secret.from_name("wandb")],
              max_containers=1,cpu=.125,memory=1024,timeout=21600,retries=0)
def track():
    """Forward durable round, optimizer, and evaluation records to one W&B run."""
    import csv
    import numpy as np
    import tempfile
    import wandb
    base=Path("/study")
    study_volume.reload()
    study=read(base/"study.json")
    with (base/"baseline.csv").open() as source:
        baseline={(r["setup_id"],int(r["policy_slot"])):r for r in csv.DictReader(source) if r["objective"]=="plain"}
    run=wandb.init(entity="sagarck",project="brawl-lab",id="ppobt28a",name="PPO against bots · 32 games",
                   group="ppo-bots",job_type="training",resume="allow",dir=tempfile.mkdtemp(prefix="ppo-wandb-"),
                   settings=wandb.Settings(disable_git=True,disable_code=True,console="off"))
    run.config.update({k:v for k,v in study.items() if k not in ("train_rounds","evaluation")},allow_val_change=True)
    run.define_metric("ppo/*",step_metric="optimizer_step")
    sent=set()
    write(base/"tracking.json",dict(url=run.url,call_id=modal.current_function_call_id()));study_volume.commit()
    try:
        while True:
            study_volume.reload()
            updates=actions=accepted=0
            for n in range(1,5):
                folder=base/f"round-{n:02d}"
                if (folder/"failure.json").exists():raise RuntimeError(str(read(folder/"failure.json")))
                mf=folder/"rollouts/manifest.json"
                if not mf.exists():break
                m=read(mf);accepted+=len(m["games"]); actions+=sum(g["actions"] for g in m["games"])
                if mf not in sent:
                    game_rows=[[g["fixture"]["setup_id"],g["fixture"]["policy_slot"],g["fixture"]["opponent_level"],
                                g["actions"],g["outcome"],g["events"]["reward"]] for g in m["games"]]
                    run.log({"round":n,"train/environment_actions":actions,"train/accepted_games":accepted,
                             f"rollouts/round_{n}":wandb.Table(columns=["setup","slot","level","actions","outcome","reward"],data=game_rows)})
                    sent.add(mf)
                complete=folder/"complete.json"
                hist=(read(complete)["history"] if complete.exists() else
                      [read(p) for p in sorted((folder/"steps").glob("*.json"))])
                for row in hist:
                    ident=(n,row["update"])
                    if ident in sent:continue
                    run.log({"optimizer_step":updates+row["update"],"round":n,**{"ppo/"+k:row[k] for k in
                             ("behavior_kl","reference_kl","gradient_norm","clipped_fraction","minibatch_actions")}})
                    sent.add(ident)
                if not complete.exists(): break
                c=read(complete);updates+=c["policy_updates"]
                if complete not in sent:
                    run.log({"round":n,"train/checkpoint_step":c["checkpoint_step"],"train/round_seconds":c["seconds"],
                             "train/round_final_kl":c["post_update_behavior_kl"],"train/weight_delta_l2":c["weights_delta_l2"]})
                    sent.add(complete)
            games=[]
            for n in range(1,10):
                p=base/f"eval-{n:02d}/scores.json"
                if not p.exists():break
                games+=read(p)
                if p not in sent:
                    run.log({"evaluation/games":len(games),"evaluation/cumulative_points":sum(g["match_points"] for g in games)})
                    sent.add(p)
            phase="evaluation" if updates and (base/"round-04/complete.json").exists() else "training"
            run.summary.update(dict(phase=phase,training_games_accepted=accepted,environment_actions=actions,
                                    evaluation_games_accepted=len(games),policy_updates=updates))
            if len(games)==70:
                keys=[(r["setup_id"],r["policy_slot"]) for r in games]
                if len(set(keys))!=70 or set(keys)!=set(baseline):raise ValueError("incomplete fixture coverage")
                deltas={k:g["match_points"]-float(baseline[k]["match_points"]) for k,g in zip(keys,games)}
                per_level={}
                rng=np.random.default_rng(101);boot=np.zeros(50000)
                for level in (1,3,4,5,6,7,8):
                    rows=[r for r in games if r["level"]==level]
                    setups=sorted({r["setup_id"] for r in rows})
                    if len(setups)!=5 or len(rows)!=10:raise ValueError("unbalanced difficulty")
                    boot+=rng.choice([deltas[s,0]+deltas[s,1] for s in setups],size=(len(boot),5)).sum(1)
                    per_level[str(level)]=sum(r["match_points"] for r in rows)
                scores=sum(r["match_points"] for r in games)
                summary=dict(phase="complete",training_games_accepted=32,evaluation_games_accepted=70,
                             environment_actions=actions,policy_updates=updates,baseline_points=38.5,ppo_points=scores,
                             paired_difference=scores-38.5,paired_95_low=float(np.quantile(boot,.025)),
                             paired_95_high=float(np.quantile(boot,.975)),points_by_level=per_level,
                             hard_stock_margin=sum(r["stocks_taken"]-r["stocks_lost"] for r in games if r["level"]>=6))
                columns=["setup_id","policy_slot","level","outcome","match_points","stocks_taken","stocks_lost"]
                run.log({"evaluation/matches":wandb.Table(columns=columns+["imitation_points"],
                         data=[[g[k] for k in columns]+[float(baseline[key]["match_points"])] for g,key in zip(games,keys)])})
                run.summary.update(summary);run.finish()
                # Verify the server-side summary independently of the live stream.
                api=wandb.Api(); stored=api.run("sagarck/brawl-lab/ppobt28a")
                stored.summary.update(summary)
                write(base/"result.json",dict(**summary,wandb_id="ppobt28a"));study_volume.commit()
                return summary
            time.sleep(25)
    except Exception as exc:
        run.summary["tracker_error"]=repr(exc);run.finish(exit_code=1);raise


def curve_score(games, baseline, entries):
    """Pair each result with imitation on the same setup and fighter slot."""
    from collections import Counter
    import numpy as np

    def key(row):
        return row["setup_id"], int(row["policy_slot"])

    fixtures = {key(row): row for row in entries}
    if len(games) != 70 or {key(row) for row in games} != set(fixtures) or set(fixtures) != set(baseline):
        raise ValueError("incomplete fixture coverage")
    totals = Counter(row["outcome"] for row in games)
    scores = {}
    deltas = {}
    hard_margin = 0
    baseline_hard_margin = 0
    for row in games:
        ident = key(row)
        level = fixtures[ident]["opponent_level"]
        reference = baseline[ident]
        points = {"win": 1, "draw": 0.5, "loss": 0}[row["outcome"]]
        if row["match_points"] != points or int(reference["level"]) != level or row["level"] != level:
            raise ValueError("incorrect difficulty or match points")
        deltas[ident] = points - float(reference["match_points"])
        scores[level] = scores.get(level, 0) + points
        if level >= 6:
            hard_margin += row["stocks_taken"] - row["stocks_lost"]
            baseline_hard_margin += int(reference["stocks_taken"]) - int(reference["stocks_lost"])
    rng = np.random.default_rng(101)
    samples = np.zeros(50000)
    for level in (1, 3, 4, 5, 6, 7, 8):
        setups = sorted({r["setup_id"] for r in games if r["level"] == level})
        if len(setups) != 5:
            raise ValueError("unbalanced difficulty")
        paired = [deltas[setup, 0] + deltas[setup, 1] for setup in setups]
        samples += rng.choice(paired, size=(len(samples), 5)).sum(axis=1)
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(points=sum(scores.values()), paired_difference=sum(deltas.values()),
                paired_95_low=float(lo), paired_95_high=float(hi), hard_stock_margin=hard_margin,
                imitation_hard_stock_margin=baseline_hard_margin, wins=totals["win"], draws=totals["draw"],
                losses=totals["loss"], points_by_level={str(k): scores[k] for k in sorted(scores)})


@curve_app.function(image=image, volumes={"/study": study_volume}, secrets=[modal.Secret.from_name("wandb")],
                   cpu=.125, memory=1024, max_containers=1, timeout=72000, retries=2)
def track_curve():
    return track_checkpoints(long_run=False)


@long_app.function(image=image, volumes={"/study": study_volume}, secrets=[modal.Secret.from_name("wandb")],
                   cpu=.125, memory=1024, max_containers=1, timeout=86400, retries=2)
def track_long():
    return track_checkpoints(long_run=True)


@continuation_app.function(image=image, volumes={"/study": study_volume}, secrets=[modal.Secret.from_name("wandb")],
                           cpu=.125, memory=1024, max_containers=1, timeout=86400, retries=2)
def track_2048():
    return track_checkpoints(long_run=False, through_2048=True)


def track_checkpoints(*, long_run, through_2048=False):
    import csv
    import tempfile
    import wandb

    base = Path("/study")
    study_volume.reload()
    plan, _, _ = segment(True, long_run, through_2048)
    study = read(base / plan)
    target = study["training_games"]
    run_id = "ppob2048" if through_2048 else "ppob1024" if long_run else "ppob256a"
    prefix = "through-2048" if through_2048 else "long" if long_run else "curve"
    with (base / "baseline.csv").open() as f:
        baseline = {(row["setup_id"], int(row["policy_slot"])): row for row in csv.DictReader(f)
                    if row["objective"] == "plain"}
    if len(baseline) != 70 or sum(float(v["match_points"]) for v in baseline.values()) != 38.5:
        raise ValueError("wrong imitation baseline")

    def wait_for(path):
        while True:
            study_volume.reload()
            if path.exists():
                return read(path)
            failure = path.parent / "failure.json"
            if failure.exists():
                raise RuntimeError(str(read(failure)))
            time.sleep(25)

    config = {k: v for k, v in study.items() if k not in ("train_rounds", "evaluation")}
    config.update(width=256, history=32, inputs="full", rounds=target//8, games_per_round=8, baseline_points=38.5)
    run = wandb.init(entity="sagarck", project="brawl-lab", id=run_id, resume="allow", group="ppo-bots",
                     name=f"PPO against bots · {target} games", job_type="training", config=config,
                     dir=tempfile.mkdtemp(prefix="ppo-curve-"), settings=wandb.Settings(disable_git=True,disable_code=True,console="off"))
    first_step = run.step
    run.define_metric("ppo/*", step_metric="optimizer_step")
    run.define_metric("checkpoint/*", step_metric="checkpoint_training_games")
    write(base / f"{prefix}-tracking.json", dict(url=run.url, call_id=modal.current_function_call_id(), run_id=run.id))
    study_volume.commit()

    def log(step, values):
        if step >= first_step:
            run.log(values, step=step)

    accepted = actions = updates = scored = 0
    results = {}
    if long_run or through_2048:
        previous_target, previous_scored, marker = ((1024, 350, "long-result.json") if through_2048
                                                    else (256, 210, "curve-result.json"))
        prior = read(base / marker)
        if (prior["phase"], prior["training_games"], prior["evaluation_games"]) != ("complete", previous_target, previous_scored):
            raise ValueError("previous checkpoint evaluation is incomplete")
        accepted, scored = prior["training_games"], prior["evaluation_games"]
        updates, actions = prior["policy_updates"], prior["environment_actions"]
        results.update(prior["checkpoints"])
        log((accepted//8)*128+81, {"training_games": accepted, "policy_updates": updates, "evaluation_games": scored,
                        "checkpoint_training_games": accepted, "checkpoint/points": results[str(accepted)]["points"]})
    for n in range(accepted//8+1, target//8+1):
        folder = base / f"round-{n:02d}"
        record = wait_for(folder / "complete.json")
        manifest = read(folder / "rollouts/manifest.json")
        accepted += record["games"]
        actions += record["actions"]
        for row in record["history"]:
            log(n*128 + row["update"], dict(round=n, optimizer_step=updates+row["update"],
                **{"ppo/"+k: row[k] for k in ("behavior_kl", "reference_kl", "gradient_norm", "clipped_fraction")}))
        updates += record["policy_updates"]
        game_rows = [[g["fixture"]["setup_id"], g["fixture"]["policy_slot"], g["fixture"]["opponent_level"],
                      g["actions"], g["outcome"], g["events"]["reward"]] for g in manifest["games"]]
        log(n*128+65, {"training_games": accepted, "environment_actions": actions, "policy_updates": updates,
                      "rollouts/games": wandb.Table(columns=["setup","slot","level","actions","outcome","reward"],data=game_rows),
                      "round/checkpoint_step": record["checkpoint_step"], "round/h100_update_seconds": record["seconds"]})
        if accepted not in study["evaluation_after_games"]:
            continue
        offset = study["evaluation_after_games"].index(accepted) * 9
        games = []
        for batch in range(1, 10):
            rows = wait_for(base / f"eval-{offset+batch:02d}/scores.json")
            games.extend(rows)
            scored += len(rows)
            log(n*128+65+batch, {"evaluation_games": scored, "checkpoint_training_games": accepted,
                                 "checkpoint_games_played": len(games)})
        score = curve_score(games, baseline, study["evaluation"])
        results[str(accepted)] = dict(checkpoint_sha256=record["checkpoint_sha256"], **score)
        columns = ["setup_id","policy_slot","level","outcome","match_points","stocks_taken","stocks_lost"]
        values = {"checkpoint_training_games": accepted, "checkpoint/points": score["points"],
                  "checkpoint/paired_difference": score["paired_difference"], "checkpoint/hard_stock_margin": score["hard_stock_margin"],
                  f"evaluation/games_at_{accepted}": wandb.Table(columns=columns+["imitation_points"],
                      data=[[r[k] for k in columns]+[float(baseline[r["setup_id"],r["policy_slot"]]["match_points"])] for r in games])}
        log(n*128+80, values)
        run.summary[f"evaluation_at_{accepted}"] = results[str(accepted)]
        write(base / f"comparison-{accepted}.json", results[str(accepted)])
        study_volume.commit()
    if (accepted, scored) != (target, 70*len(study["evaluation_after_games"])):
        raise ValueError("incomplete learning curve")
    summary = dict(training_games=accepted, evaluation_games=scored, environment_actions=actions, policy_updates=updates,
                   baseline_points=38.5, phase="complete", checkpoints=results)
    run.summary.update(summary)
    run.finish()
    stored = wandb.Api().run(f"sagarck/brawl-lab/{run_id}")
    stored.summary.update(summary)
    write(base / f"{prefix}-result.json", summary)
    study_volume.commit()
    return summary


@followup_app.function(image=image, volumes={"/study": study_volume}, secrets=[modal.Secret.from_name("wandb")],
                       cpu=.125, memory=1024, max_containers=1, timeout=1200,
                       schedule=modal.Period(minutes=15))
def track_4096():
    """Sync sealed rounds in short calls so tracking outlives any single container."""
    import tempfile
    import wandb
    from brawl_lab.chosen_followup import compare

    root = Path("/study")
    study_volume.reload()
    if (root / "through-4096-result.json").exists():
        return
    progress = root / "through-4096-tracking.json"
    if progress.exists():
        cursor = read(progress)
    else:
        previous = read(root / "through-2048-result.json")
        cursor = dict(round=256, training_games=2048, environment_actions=previous["environment_actions"],
                      policy_updates=previous["policy_updates"], run_id="ppob4096")
    last = cursor["round"]
    ready = []
    for number in range(last+1,513):
        path=root/f"round-{number}/complete.json"
        if not path.exists(): break
        ready.append(read(path))
    final = (root / "eval-80/scores.json").exists()
    if progress.exists() and not ready and not final:
        return
    spec = read(root / "through-4096.json")
    config = {k:spec[k] for k in ("seed","learning_rate","epochs","windows_per_minibatch",
                                    "max_policy_steps_per_round","behavior_kl_stop","reference_kl_coefficient")}
    config.update(continuation_from=2048,target_training_games=4096,games_per_round=8,
                  chosen_setups=50,slots_per_setup=2,parent=read(root/"round-256/complete.json")["checkpoint_sha256"])
    with tempfile.TemporaryDirectory() as tmp, wandb.init(entity="sagarck", project="brawl-lab", id=cursor["run_id"],
            resume="allow", group="ppo-bots", name="PPO through 4,096 · fresh Chosen comparison", job_type="training",
            config=config, dir=tmp, settings=wandb.Settings(disable_git=True,disable_code=True,console="off")) as run:
        cursor["url"] = run.url
        first_step = run.step
        if not progress.exists() and first_step <= 256:
            run.log({"training_games":2048,"optimizer_step":cursor["policy_updates"]},step=256)
        for record in ready:
            n=record["round"]
            if n!=cursor["round"]+1 or record["games"]!=8: raise ValueError("Invalid sealed round")
            cursor["round"]=n
            cursor["training_games"]+=record["games"]
            cursor["environment_actions"]+=record["actions"]
            cursor["policy_updates"]+=record["policy_updates"]
            if n>=first_step:
                run.log(dict(training_games=cursor["training_games"],optimizer_step=cursor["policy_updates"],
                             environment_actions=cursor["environment_actions"],h100_update_seconds=record["seconds"],
                             post_update_behavior_kl=record["post_update_behavior_kl"],
                             **{"ppo/"+k:record["history"][-1][k] for k in ("behavior_kl","reference_kl","gradient_norm","clipped_fraction")}),step=n)
        if final:
            if cursor["round"]!=512: raise ValueError("Missing training receipts")
            arms = {}
            for games,offset in ((2048,54),(4096,67)):
                arms[games]=[row for group in range(1,14) for row in read(root/f"eval-{offset+group:02d}/scores.json")]
            result=compare(arms,spec["chosen_comparison"]["fixtures"])
            if first_step<=513:
                run.log({"chosen_comparison":result,"training_games":4096,"scored_games":200},step=513)
            run.summary.update({"scored_games":200,"chosen_comparison":result})
        run.summary.update({"training_games":cursor["training_games"],"optimizer_step":cursor["policy_updates"],
                            "environment_actions":cursor["environment_actions"]})
    write(progress,cursor)
    if final:
        write(root/"through-4096-result.json",dict(**cursor,scored_games=200,comparison=result))
    study_volume.commit()
