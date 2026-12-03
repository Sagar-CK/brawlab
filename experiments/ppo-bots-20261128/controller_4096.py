"""Continue the sealed policy for 256 eight-game rounds, then compare both frozen endpoints."""
import fcntl
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import time

from controller import ROOT, PYTHON, exchange, read, sha, train, write

PLAN_SHA = "5193db273d7568ef88f62b5284b0ad60ed17cc4cdab1cae62da763a0fd0fd0a6"
POLICY_SHA = "13d22cee912d67738c8db6965b537c98dc9f3cba3e430b3aa829bf5fa284b7e7"
OPTIMIZER_SHA = "dae4fc56b315e02a34cb329ee1ec555a1eb47319671f6e3fc9146646ea333dd0"
ROLLING_SHA = "3aba1decbc3661e0fd57d0304d2d42ce57ebde1bfbb433f78b16708651863c68"
STATUS = ROOT / "through-4096-status.json"
EVAL = ROOT.parent / "chosen-followup-20261201"
transfer = partial(exchange, through_4096=True)


def plan():
    data = (ROOT / "through-4096.json").read_bytes()
    if sha(data) != PLAN_SHA:
        raise ValueError("Continuation fixture plan changed")
    return json.loads(data)


def chosen(games):
    sys.path.insert(0, str(EVAL))
    from common_evaluation import play_fixtures
    release = ROOT / f"round-{games // 8}"
    state = read(release / "complete.json")
    if sha((release / "policy.pt").read_bytes()) != state["checkpoint_sha256"]:
        raise ValueError("Scoring checkpoint differs from sealed weights")
    arm = f"ppo{games}"
    folder = EVAL / arm
    with (ROOT / "spectator.lock").open("a") as spectator:
        # play_fixtures uses the same shared spectator lock as prior evaluations.
        fcntl.flock(spectator, fcntl.LOCK_SH)
        play_fixtures(folder, plan()["chosen_comparison"]["fixtures"], arm,
                      f"round-{games // 8}/policy.pt", state["checkpoint_step"], state["checkpoint_sha256"],
                      rolling_name="rolling_eval_4096", rolling_sha=ROLLING_SHA)


def run():
    settings = plan()
    parent = ROOT / "round-256"
    start = read(parent / "complete.json")
    prior = read(ROOT / "through-2048-status.json")
    if ((prior["phase"], prior["training_games"], prior["updates"]) != ("complete", 2048, 13009)
            or start["optimizer_sha256"] != OPTIMIZER_SHA or start["checkpoint_sha256"] != POLICY_SHA
            or sha((parent / "policy.pt").read_bytes()) != POLICY_SHA):
        raise ValueError("Invalid continuation parent")
    updates = prior["updates"]

    def status(phase, games, **extra):
        write(STATUS, dict(phase=phase, training_games=games, target=4096, updates=updates, time=time.time(), **extra))

    parent_sha = POLICY_SHA
    for number in range(257, 513):
        marker = ROOT / f"round-{number}/complete.json"
        if not marker.exists():
            status("collecting", (number-1)*8, number=number)
            def in_round(phase):
                status(phase, (number-1)*8, number=number, collected_games=number*8)
            train(number, settings, in_round, transfer)
        record = read(marker)
        if (record["round"], record["games"], record["parent_sha256"]) != (number, 8, parent_sha):
            raise ValueError(f"Invalid sealed round {number}")
        updates += record["policy_updates"]
        parent_sha = record["checkpoint_sha256"]

    accepted = 0
    for games, offset in ((2048, 54), (4096, 67)):
        phase = f"ppo{games}"
        status("evaluating", 4096, arm=phase, accepted=accepted, total=200)
        folder = EVAL / phase
        if not (folder / "complete.json").exists():
            subprocess.run(["sudo","-n","ip","netns","exec","brawl-local-matches","sudo","-nu","user","-H","env",
                            "OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",PYTHON,
                            str(Path(__file__).resolve()), "chosen", str(games)],check=True)
        receipt = read(folder / "complete.json")
        entries = settings["chosen_comparison"]["fixtures"]
        if (receipt["games"], receipt["checkpoint_sha256"]) != (100, read(ROOT / f"round-{games//8}/complete.json")["checkpoint_sha256"]):
            raise ValueError("Invalid Chosen evaluation receipt")
        for group in range(1, 14):
            trial = folder / f"final-{group:02d}/diagnostics/rolling"
            rows = read(trial/"result.json")["matches"]
            frozen = entries[(group-1)*8:group*8]
            if len(frozen) != len(rows): raise ValueError("Incomplete Chosen group")
            fields = ("setup_id","policy_slot","level","outcome","match_points","stocks_taken","stocks_lost",
                      "damage_dealt","damage_taken","seconds","policy_ms_median")
            for lane,(entry,row) in enumerate(zip(frozen,rows,strict=True),1):
                proof = read(trial / f"BrawlhallaAirBoat{lane}/accepted.json")
                if (proof["row"] != row or proof["checkpoint"] != receipt["checkpoint_sha256"]
                        or (row["setup_id"],row["policy_slot"],row["level"]) != (entry["setup_id"],entry["policy_slot"],8)):
                    raise ValueError("Incorrect Chosen fixture or policy")
            body = json.dumps([{k:r[k] for k in fields} for r in rows],sort_keys=True).encode()
            if transfer(f"/eval/{offset+group}/scores","PUT",body)["bytes"] != len(body):
                raise ValueError("Scores transfer incomplete")
            accepted += len(rows)
    if accepted != 200: raise ValueError("Incomplete paired comparison")
    status("complete",4096,accepted=accepted,total=200)
    (ROOT/"through-4096-complete").touch()


if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="chosen" and int(sys.argv[2]) in (2048,4096):
        chosen(int(sys.argv[2]))
    elif len(sys.argv)==1:
        with (ROOT/"through-4096.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                run()
            except Exception as exc:
                old=read(STATUS) if STATUS.exists() else {}
                write(STATUS,{**old,"state":"blocked","error":repr(exc),"time":time.time()})
                raise
    else:
        raise SystemExit("Unexpected controller arguments")
