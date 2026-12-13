"""Run on Boat outside the game namespace. Only the arena process enters it."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess as sp
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
STUDY = json.loads((ROOT/"study.json").read_bytes())
PYTHON = str(Path.home()/"brawl-policy-env/bin/python")
ENV = dict(os.environ,PYTHONPATH=str(ROOT.parent/"same-day-evaluator"),OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(p, obj):
    t=p.with_suffix(".tmp"); t.write_text(json.dumps(obj,indent=2)+"\n"); t.replace(p)


def exchange(path, method="GET", payload=None, binary=False, *, extension=False, long_run=False, through_2048=False, through_4096=False):
    url=(ROOT/(".4096-url" if through_4096 else ".2048-url" if through_2048 else ".long-url" if long_run else ".curve-url" if extension else ".url")).read_text().strip()
    if not url.startswith("https://") or not url.endswith(".modal.run"): raise ValueError("unexpected transfer URL")
    headers={"Authorization":"Bearer "+(ROOT/".key").read_text().strip()}
    if payload is not None: headers["X-Sha256"]=sha(payload)
    req=urllib.request.Request(url+path,data=payload,headers=headers,method=method)
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req,timeout=150) as r: body=r.read()
            return body if binary else json.loads(body)
        except urllib.error.HTTPError as e:
            if e.code not in (408,429,500,502,503,504): raise RuntimeError(f"{path} {e.code} {e.read(400)!r}") from e
        except (TimeoutError,ConnectionError,urllib.error.URLError):pass
        time.sleep(min(30,2**attempt))
    raise RuntimeError(f"transfer failed for {path}")


def read(p):
    return json.loads(p.read_bytes())


def collect(phase, n, study):
    folder=ROOT/f"{phase}-{n:02d}"
    def accepted():return list(folder.glob("diagnostics/*/result.json"))
    if not accepted():
        # The first training batch may already be running when this service attaches.
        if phase=="train" and n==1:
            while sp.run(["systemctl","--user","is-active","--quiet","brawl-ppo-pilot-first"]).returncode==0:
                time.sleep(10)
        if not accepted():
            sp.run(["sudo","-n","ip","netns","exec","brawl-local-matches","sudo","-nu","user","-H","env",
                    "OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",PYTHON,str(ROOT/"play.py"),phase,str(n)],check=True)
    [result]=accepted()
    data=read(result)
    expected=study["train_rounds"][n-1] if phase=="train" else study["evaluation"][(n-1)*8:n*8]
    keys=lambda rows: {(r["setup_id"],r["policy_slot"]) for r in rows}
    if len(data["matches"])!=len(expected) or keys(data["matches"])!=keys(expected):
        raise ValueError("incomplete or unexpected fixtures")
    return folder,data


def train(n, study, set_phase, transfer):
    folder,_=collect("train",n,study)
    set_phase("packing")
    packed=folder/"rollouts"
    if not (packed/"manifest.json").exists():
        sp.run([PYTHON,str(ROOT/"pack_round.py"),str(n)],env=ENV,check=True)
    release=ROOT/f"round-{n:02d}"
    release.mkdir(exist_ok=True)
    marker=release/"complete.json"
    if not marker.exists():
        for p in [*sorted(packed.glob("*.npz")),packed/"manifest.json"]:
            answer=transfer(f"/round/{n}/{p.name}","PUT",p.read_bytes())
            if answer["bytes"]!=p.stat().st_size:raise ValueError("upload size differs")
        set_phase("updating")
        transfer(f"/round/{n}/submit","POST",b"")
        for _ in range(90):
            info=transfer(f"/round/{n}/status")
            if "checkpoint_sha256" in info: break
            time.sleep(12)
        else: raise RuntimeError("Modal update did not finish")
        weights=transfer(f"/round/{n}/weights",binary=True)
        if sha(weights)!=info["checkpoint_sha256"] or info["manifest_sha256"]!=sha((packed/"manifest.json").read_bytes()):
            raise ValueError("Modal checkpoint or training inputs differ")
        tmp=release/"policy.part"; tmp.write_bytes(weights); tmp.replace(release/"policy.pt")
        write(marker,info)
    info=read(marker)
    if (sha((release/"policy.pt").read_bytes())!=info["checkpoint_sha256"] or
            info["parent_sha256"]!=read(packed/"manifest.json")["behavior_sha256"] or
            info["round"]!=n or info["games"]!=8):raise ValueError("invalid returned weights")
    return info["policy_updates"]


def evaluate(checkpoint_round, n, study, transfer):
    phase, offset = {4: ("eval", 0), 16: ("eval128", 9), 32: ("eval256", 18), 64: ("eval512", 27), 128: ("eval1024", 36), 256: ("eval2048", 45)}[checkpoint_round]
    folder, data = collect(phase, n, study)
    rows=[{k:r[k] for k in ("setup_id","policy_slot","level","outcome","match_points","stocks_taken","stocks_lost",
                             "policy_ms_median")} for r in data["matches"]]
    # Verify sidecar identities and the held-out schedule before publishing these scores.
    fixtures={(e["setup_id"],e["policy_slot"]):e for e in study["evaluation"]}
    target=read(ROOT / f"round-{checkpoint_round:02d}/complete.json")
    import numpy as np
    for r in data["matches"]:
        [header]=folder.glob("diagnostics/*/*/matches/"+r["file"])
        if read(header)["config"]["entry"]!=fixtures[r["setup_id"],r["policy_slot"]]:raise ValueError("fixture changed")
        with np.load(header.with_suffix(".policy.npz")) as side:
            if json.loads(str(side["meta"]))["behavior_sha256"]!=target["checkpoint_sha256"]:raise ValueError("incorrect final checkpoint")
    body=json.dumps(rows,sort_keys=True).encode()
    transfer(f"/eval/{offset+n}/scores","PUT",body)
    return len(rows)


def wait_for_pilot(status_file):
    service = "brawl-ppo-bots-pilot.service"
    while True:
        previous = read(ROOT / "status.json")
        if previous.get("phase") == "complete" and (previous["training_games"], previous["evaluation_games"]) == (32, 70):
            return previous
        write(status_file, dict(phase="waiting_for_32_game_evaluation", training_games=previous.get("training_games", 0),
                                evaluation_games=previous.get("evaluation_games", 0), time=time.time()))
        state = sp.check_output(["systemctl", "--user", "show", service, "-p", "ActiveState", "--value"], text=True).strip()
        if state == "failed":
            raise RuntimeError("the 32-game service failed; see its status and journal")
        if state == "inactive":
            sp.run(["systemctl", "--user", "start", "--no-block", service], check=True)
        time.sleep(20)


def main(extension, status_file, *, long_run=False, through_2048=False):
    from functools import partial
    transfer = partial(exchange, extension=extension, long_run=long_run, through_2048=through_2048)
    study = read(ROOT / "extension.json") if extension else STUDY
    if through_2048:
        previous = read(ROOT / "through-1024.json")
        study = read(ROOT / "through-2048.json")
        if (len(study["train_rounds"]) != 256 or study["training_games"] != 2048
                or study["evaluation_after_games"] != [*previous["evaluation_after_games"], 2048]
                or {**study, "train_rounds": study["train_rounds"][:128], "training_games": 1024,
                    "evaluation_after_games": study["evaluation_after_games"][:-1]} != previous):
            raise ValueError("2,048-game continuation differs from the frozen design")
        prior = read(ROOT / "through-1024-status.json")
        tr, ev, updates = prior["training_games"], prior["evaluation_games"], prior["updates"]
        if (prior["phase"], tr, ev, updates) != ("complete", 1024, 350, 6821):
            raise ValueError("preceding PPO run incomplete")
        marker = read(ROOT / "round-128/complete.json")
        if (marker["checkpoint_sha256"] != "c27e171c3988ea226bbd19942faa93cedbe06def71a2b11c18d0fa516c84f0d1"
                or sha((ROOT / "round-128/policy.pt").read_bytes()) != marker["checkpoint_sha256"]):
            raise ValueError("unexpected PPO continuation parent")
        start, end, checkpoints = 129, 256, (256,)
    elif long_run:
        previous = read(ROOT / "extension.json")
        study = read(ROOT / "through-1024.json")
        if {**study, "train_rounds": study["train_rounds"][:32], "training_games": 256,
            "evaluation_after_games": study["evaluation_after_games"][:3]} != previous:
            raise ValueError("changed training or evaluation design")
        prior = read(ROOT / "extension-status.json")
        tr, ev, updates = prior["training_games"], prior["evaluation_games"], prior["updates"]
        if (prior["phase"], tr, ev, updates) != ("complete", 256, 210, 1641):
            raise ValueError("the preceding run is incomplete")
        start, end, checkpoints = 33, 128, (64, 128)
    elif extension:
        if {k: study[k] for k in STUDY if k != "train_rounds"} != {k: v for k, v in STUDY.items() if k != "train_rounds"}:
            raise ValueError("pilot and continuation settings differ")
        if study["train_rounds"][:4] != STUDY["train_rounds"] or study["evaluation_after_games"] != [32, 128, 256]:
            raise ValueError("pilot fixtures or checkpoint schedule changed")
        prior = wait_for_pilot(status_file)
        tr, ev, updates = prior["training_games"], prior["evaluation_games"], prior["updates"]
        start, end, checkpoints = 5, 32, (16, 32)
    else:
        tr = ev = updates = 0
        start, end, checkpoints = 1, 4, (4,)

    def status(phase, number=0, **extra):
        write(status_file, {**dict(phase=phase, number=number, training_games=tr, evaluation_games=ev,
                                   updates=updates, time=time.time()), **extra})

    for n in range(start, end + 1):
        status("collecting", n)

        def set_phase(phase):
            status(phase, n, training_games=8*n)

        updates += train(n, study, set_phase, transfer)
        tr += 8
        if n in checkpoints:
            for batch in range(1, 10):
                status("evaluating", batch, checkpoint_training_games=tr)
                ev += evaluate(n, batch, study, transfer)
    if (tr, ev) != ((2048, 420) if through_2048 else (1024, 350) if long_run else (256, 210) if extension else (32, 70)):
        raise ValueError("incomplete run")
    status("complete")
    if through_2048:
        (ROOT / "through-2048-complete").touch()


if __name__ == "__main__":
    extension = sys.argv[1:] == ["--extension"]
    long_run = sys.argv[1:] == ["--through-1024"]
    through_2048 = sys.argv[1:] == ["--through-2048"]
    if sys.argv[1:] and not (extension or long_run or through_2048):
        raise SystemExit("expected --extension or no arguments")
    status_file = ROOT / ("through-2048-status.json" if through_2048 else "through-1024-status.json" if long_run else "extension-status.json" if extension else "status.json")
    lock_name = "through-2048.lock" if through_2048 else "through-1024.lock" if long_run else "extension.lock" if extension else "controller.lock"
    with (ROOT / lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main(extension, status_file, long_run=long_run, through_2048=through_2048)
        except Exception as exc:
            old = read(status_file) if status_file.exists() else {}
            write(status_file, {**old, "state": "blocked", "error": repr(exc)})
            raise
