"""Train against the fixed 4,096-game snapshot on Boat's offline arenas."""
import argparse
from array import array
import fcntl
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import zlib

from evaluate import BASE, PPO, ROOT, read, sha

REPO = BASE / "same-day-evaluator"
PARENT = PPO / "round-512/policy.pt"
OPT = ROOT / "optimizer-4096.pt"
RUNTIME_SHA = "fdbcd857057c62d7449a18a1e54d0c32affb4d631d2d4abcf80e49720180af54"
TRAINING_POLICY_SHA = "c313aada5bb1ec859496a3716edc23eb7fac5feeb86056c021be7f5897745b8f"
sys.path[:0] = [str(REPO), str(PPO)]
import brawl_lab
brawl_lab.__path__.insert(0, str(ROOT / "modules"))


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def identities():
    plan = read(ROOT / "selfplay.json")
    cp = plan["checkpoint"]
    if (sha(PARENT) != cp["checkpoint_sha256"] or sha(OPT) != cp["optimizer_sha256"]
            or sha(PPO / "through-4096.json") != plan["previous_plan_sha256"]
            or sha(ROOT / "selfplay.swf") != RUNTIME_SHA
            or sha(PPO / "parent.pt") != plan["reference_sha256"]
            or [len(batch) for batch in plan["rounds"]] != [8]*32
            or read(ROOT / "status.json").get("sealed") != 700):
        raise ValueError("Pilot identities or preceding evaluation differ")
    return plan


def source(number):
    if number == 1:
        return PARENT, OPT, read(PPO / "round-512/complete.json")
    folder = ROOT / f"update-{number-1:02d}"
    marker = read(folder / "complete.json")
    cp, optimizer = folder/"policy.pt", folder/"optimizer.pt"
    if sha(cp) != marker["checkpoint_sha256"] or sha(optimizer) != marker["optimizer_sha256"]:
        raise ValueError("Previous learner checkpoint or optimizer changed")
    return cp, optimizer, marker


def make_lanes(runner, spec):
    roots = ROOT / "apps"
    roots.mkdir(exist_ok=True)
    # Keep the scored evaluator's games and the Wine prefix intact. Only these
    # separate app directories contain the two-controller research recorder.
    old = runner.OUT
    runner.OUT = BASE / "linux-study"
    try:
        original = list(runner.lanes(8, spec))
    finally:
        runner.OUT = old
    lanes = {}
    for name, app, area in original:
        dest = roots / name
        if not dest.exists():
            tmp = roots / (name + ".preparing")
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(app, tmp, copy_function=os.link)
            (tmp/"BrawlhallaAir.swf").unlink()
            os.link(ROOT/"selfplay.swf", tmp/"BrawlhallaAir.swf")
            tmp.rename(dest)
        if sha(dest/"BrawlhallaAir.swf") != RUNTIME_SHA or not os.path.samefile(dest/"Brawlhalla.exe",app/"Brawlhalla.exe"):
            raise ValueError(f"Private lane identity changed: {name}")
        lanes[name] = (dest, area)
    return lanes


def install_players(shared, cpu, base_player, opponent_model, cp, fixtures, opponent_digest):
    import numpy as np
    original = shared.player
    # Each worker gets a fresh pair of histories and independent random draws.
    def player(args, checkpoint, loaded, cwd, env, log):
        area = Path(args[args.index("--bridge")+1]).parent
        [entry] = read(area/"autoplay.json")["schedule"]
        if entry not in fixtures:
            raise ValueError("Unexpected training entry")
        learner = cpu.CpuPlayer
        class TwoPlayers(learner):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                seed = entry["opponent_rng_seed"]
                self.other = base_player(opponent_model[0],opponent_model[1],8,"sample",1,
                                         np.random.default_rng(seed),3,1,dump=True,first_four_powers=True)
                self.other.sampling_seed = seed
                self.other.log["action_logp"] = array("d")
                rng = self.other.rng
                logs = self.other.log["action_logp"]
                class Sampler:
                    def choice(self, count, *, p):
                        action = rng.choice(count,p=p)
                        logs.append(math.log(p[action]))
                        return action
                self.other.rng = Sampler()
            def step(self, request):
                slot = request["index"]
                if slot != entry["policy_slot"]:
                    raise ValueError("Learner slot differs")
                a = super().step(request)
                b = self.other.step({**request, "index":1-slot})
                return a | (b << 10)
            def save(self, path, meta):
                super().save(path,meta)
                self.other.save(path.with_suffix(".opponent.npz"),
                                {**meta,"checkpoint":str(PARENT),"behavior_sha256":opponent_digest,
                                 "step":opponent_model[3],"slot":1-entry["policy_slot"]})
        cpu.CpuPlayer = TwoPlayers
        return original(args, checkpoint, loaded, cwd, env, log)
    shared.player = player


def opponent_audit(directory, entry, row, weights, expected):
    import numpy as np
    from brawl_lab import state_v6
    from brawl_lab.collector_dataset import record_dtype
    header = directory / "matches" / row["file"]
    h = read(header)
    side = header.with_suffix(".policy.opponent.npz")
    packed = directory / "parity-recordings" / header.with_suffix(".npz").name
    rec = state_v6.record_from_npz(packed, weights["vocab"], weights["assets"], first_four_powers=True)
    raw = np.frombuffer(zlib.decompress(header.with_suffix(".bin.z").read_bytes()),dtype=record_dtype(h))
    raw = raw[raw["t"] >= h["result"]["match_start"]]
    slot = 1-entry["policy_slot"]
    masks = raw[f"e{h['entity_ids'][slot]}_"+h["layout"]["aliases"]["input_mask"]].astype("int64") & 1023
    with np.load(side,allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        ticks = raw["t"].astype("int64")-h["result"]["match_start"]
        if (h.get("self_play") is not True or meta["behavior_sha256"] != expected
                or meta["sampling_seed"] != entry["opponent_rng_seed"] or meta["slot"] != slot
                or not np.array_equal(data["t"], ticks) or not np.array_equal(masks[1:],data["mask"][:-1])
                or not np.isfinite(data["action_logp"]).all() or len(data["action_logp"]) != len(ticks)):
            raise ValueError("Opponent control or policy identity mismatch")
        sampled = data["input_t"]
        indexes = np.searchsorted(ticks,sampled)
        if not len(sampled) or not np.array_equal(ticks[indexes],sampled):
            raise ValueError("Missing opponent observation ticks")
        for key in (*state_v6.PER_TICK,"static"):
            live = data["input_"+key]
            for index, pos in enumerate(indexes):
                if not np.array_equal(live[index],state_v6.chunk_of(rec,pos,1,slot)[key],equal_nan=True):
                    raise ValueError(f"Opponent input differs on {key} at {ticks[pos]}")
    write(directory/"opponent-parity.json",dict(sha256=sha(side),policy_sha256=expected,
                                               applied=len(ticks)-1,observation_samples=len(sampled)))


def prepare_opponent(repo):
    """Compile the frozen opponent once before the eight arena workers fork."""
    import numpy as np
    import torch
    from brawl_lab import state_play_cpu, state_v6

    loaded = state_play_cpu.load_cpu_policy(PARENT, 1)
    model = loaded[0]
    fixture = next((repo / "fixture/matches").glob("*.policy.npz"))
    with np.load(fixture) as data, torch.inference_mode():
        chunk = {key: data["input_" + key][0] for key in (*state_v6.PER_TICK, "static")}
        model.step(state_v6.batch_tensors([chunk], "cpu"), model.new_cache())
    if hasattr(model.graph, "last_keys"):
        model.graph.last_keys[:] = [None] * len(model.graph.last_keys)
        model.graph.values[:] = [None] * len(model.graph.values)
    return loaded


def rollout(number, plan):
    import torch
    from brawl_lab import state_play_cpu
    import rolling_eval_4096 as rolling
    import shared_policy
    if (subprocess.check_output(["ip","route"]).strip() or subprocess.check_output(["ip","-o","link"]).count(b"\n")!=1
            or subprocess.run(["pgrep","-ix","steam.exe"],stdout=subprocess.DEVNULL).returncode):
        raise RuntimeError("Offline Steam namespace unavailable")
    cp, _, marker = source(number)
    entries = plan["rounds"][number-1]
    folder = ROOT/f"train-{number:02d}"
    folder.mkdir(exist_ok=True)
    rolling.checked_write(folder/"schedule.json",entries)
    group = folder/"batch-01"
    trial = group/"diagnostics/rolling"
    if (trial/"result.json").exists():
        return
    api = runpy.run_path(str(PPO/"collect.py"))
    base_player = state_play_cpu.CpuPlayer
    def benchmark(runner, task, spec):
        arm = next(a for a in spec["arms"] if a["name"] == task.arm)
        lanes = make_lanes(runner,spec)
        learner = shared_policy.prepare(cp,runner.REPO)
        other = learner if cp == PARENT else prepare_opponent(runner.REPO)
        original_validate = runner.validate
        weights = torch.load(PARENT, map_location="cpu",weights_only=True,mmap=True)
        def validate(area, fixtures, policy, config):
            rows = original_validate(area,fixtures,policy,config)
            for entry,row in zip(fixtures,rows,strict=True):
                opponent_audit(area,entry,row,weights,plan["checkpoint"]["checkpoint_sha256"])
            return rows
        runner.validate = validate
        install_players(shared_policy,state_play_cpu,base_player,other,cp,entries,plan["checkpoint"]["checkpoint_sha256"])
        ref = next((PPO/"train-512").glob("diagnostics/*/BrawlhallaAirBoat1/autoplay.json")).parent
        jobs = []
        for i,entry in enumerate(entries,1):
            name = f"BrawlhallaAirBoat{i}"
            config = read(ref/"autoplay.json")
            config["schedule"] = [entry]
            config["policy"]["two_policies"] = True
            config["policy"]["entity_index"] = entry["policy_slot"]
            jobs.append(rolling.Fixture(1,name,entry,(json.dumps(config,indent=2)+"\n").encode(),
                                        (ref/"warp.json").read_bytes(),trial))
        env = dict(os.environ,DISPLAY=":0",WINEPREFIX=str(runner.WINE),SteamAppId="291550",
                   SteamGameId="291550",WINEDEBUG="-all",BRAWL_GAME_YIELD="0",
                   OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        rolling.run_queue(runner,jobs,lanes,cp,learner,env,shared_policy,arm,spec,entries,folder)
    api["collect"]("selfplay",folder=folder,parent_sha=marker["checkpoint_sha256"],checkpoint=cp,
                   step=marker["checkpoint_step"],instances=8,label=f"selfplay-{number:02d}",
                   schedule_sha=sha(folder/"schedule.json"),
                   source=BASE/"success-weighted-20261126/resume-20261125/run-shared.py",
                   runner_sha="b0b1021c88aaf4dd873e1e19df48e1c8c72edd71f095fdcab548a4eaf66c4b40",
                   rolling_benchmark=benchmark)


def update(number,plan):
    # The offline evaluator has an older inference-only copy of the policy.
    training_modules = ROOT / "modules" / "training"
    if sha(training_modules / "state_v6.py") != TRAINING_POLICY_SHA:
        raise ValueError("The training policy implementation differs")
    brawl_lab.__path__.insert(0, str(training_modules))
    import torch
    from brawl_lab.ppo_pilot import train_round
    torch.set_num_threads(6)
    group = ROOT/f"train-{number:02d}/batch-01"
    cp, opt, marker = source(number)
    [result] = group.glob("diagnostics/*/result.json")
    entries = plan["rounds"][number-1]
    if read(group/"schedule.json") != entries or len(read(result)["matches"]) != 8:
        raise ValueError("Training group incomplete")
    for i,entry in enumerate(entries,1):
        area = result.parent/f"BrawlhallaAirBoat{i}"
        proof = read(area/"accepted.json")
        if (proof["checkpoint"] != marker["checkpoint_sha256"] or proof["row"]["setup_id"] != entry["setup_id"]
                or proof["row"]["policy_slot"] != entry["policy_slot"] or not read(area/"opponent-parity.json")["applied"]):
            raise ValueError("Missing dual-policy acceptance")
    pack = runpy.run_path(str(PPO/"pack.py"))["export"]
    pack(group,source=cp,parent_sha=marker["checkpoint_sha256"],schedule_file=group/"schedule.json",
         reserved_file=PPO/"reserved-seeds.json",expected_games=8)
    settings = read(PPO/"through-4096.json")
    settings["train_rounds"] += plan["rounds"]
    output = ROOT/f"update-{number:02d}"
    output.mkdir(exist_ok=True)
    result = train_round(settings,512+number,cp,PPO/"parent.pt",group/"rollouts",output,opt,
                         record=lambda row: write(output/"latest-step.json",row),device="cpu")
    write(output/"complete.json",dict(**result,opponent_sha256=plan["checkpoint"]["checkpoint_sha256"]))


def controller(plan):
    budget = read(ROOT/"budget.json")
    end = budget["started"] + (budget["usd_cap"]-0.5) / budget["boat_hourly_reserve_usd"] * 3600
    with (ROOT/"selfplay.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for n in range(1,33):
            if not (ROOT/f"update-{n:02d}/complete.json").exists():
                for phase in ("rollout","update"):
                    status = dict(phase=phase,round=n,trained=(n-1)*8,total=256,asof=time.time())
                    write(ROOT/"selfplay-status.json",status)
                    args = [sys.executable,__file__,phase,str(n)]
                    if phase=="rollout":
                        args = ["sudo","-n","ip","netns","exec","brawl-local-matches","sudo","-nu","user","-H","env",
                                "OMP_NUM_THREADS=1","MKL_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",*args]
                    remaining = end-time.time()
                    if remaining <= 0:
                        raise RuntimeError("Phase spending allowance reached")
                    subprocess.run(args,timeout=remaining,check=True)
            source(n+1)
        write(ROOT/"selfplay-status.json",dict(phase="complete",trained=256,total=256,asof=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["check","controller","rollout","update"])
    parser.add_argument("round",type=int,nargs="?",choices=range(1,33))
    args = parser.parse_args()
    plan = identities()
    if args.phase=="check":
        print("Pinned 4,096 checkpoint, original optimizer and 32 x 8 self-play games verified")
    elif args.phase=="controller":
        controller(plan)
    elif args.round is not None:
        {"rollout":rollout,"update":update}[args.phase](args.round,plan)
    else:
        parser.error("A round is required")
