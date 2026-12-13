"""Closed-loop evaluation: a state-policy checkpoint plays one fighter against bots in the private arena copies.

Runs N matches against each bot level with a fixed schedule (stage, bot levels and the game's global RNG seed per
match), so every checkpoint faces identical setups; a bot-vs-bot match with the same seed replays exactly. Each
arena copy (data/game-mod/scripts/arena.sh, offline and sandboxed) gets its own policy server
(brawl_lab.state_play). The report scores the policy fighter: win rate, stocks taken and lost, damage dealt and
taken, match length, input changes per second and the share of ticks with no input. --reference replaces the
policy with the bot of --as-level, the teacher it imitates, on the same schedule.

Expert labels (DAgger data; copies built from data/game-mod/scripts/make_arena_dagger.py, e.g. --prefix D): --expert
also runs the policy fighter's own bot every step and saves the mask it would have held (<stem>.expert.bin), without
changing the match; --expert-drives applies the bot's mask instead (the matched behaviour-cloning control, same
schedule and pipeline). Use a --seed other than the evaluation's so training matches never repeat evaluation ones.
--expert-clear N (default 1) drops a queued bot attack the policy didn't press on N of the bot's presses, so labels
follow the current state instead of an old plan; 0 is round 1's labels (make_arena_dagger.py explains).

Usage: python -m brawl_lab.state_arena runs/RUN/policy-best.pt --matches 2 --levels 3 --out runs/arena/NAME
       python -m brawl_lab.state_arena --reference --as-level 8 --matches 10 --out runs/arena/reference-chosen
       python -m brawl_lab.state_arena CKPT --prefix D --expert --seed 101 --levels 6 7 8 --out runs/dagger/r1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from .collector_dataset import record_dtype
from .replay_metrics import fight_metrics, stock_outcome
from .state_stats import LEVELS

REPO = Path(__file__).resolve().parents[1]
GAME_MOD = REPO / "data" / "game-mod"
ARENA = Path.home() / "BrawlLabState" / "arena"
STAGES = ["SmallBrawlhaven", "SmallBlackguard", "SmallDragon", "SmallEnigma", "SmallFangwild", "SmallFortress",
          "SmallGalvanPrime", "SmallGreatHall", "SmallKingsPass", "SmallRefineryDoors", "SmallSeven", "SmallStadium",
          "SmallTemple"]


SELF_DESTRUCT_DAMAGE = 50  # bots are KO'd at a median of 189 damage; under 50 almost always means falling out alone


def schedule(levels, matches, as_level, base_seed):
    """Match k against level L: seed and stage depend only on (base_seed, L, k), never on the checkpoint."""
    out = []
    for level in levels:
        for k in range(matches):
            seed = int(np.random.default_rng([base_seed, level, k]).integers(1, 2**31 - 1))
            out.append({"seed": seed, "stage": STAGES[(k + level) % len(STAGES)], "difficulty": [as_level, level]})
    return out


EXPERT = np.dtype([("t", "<i4"), ("expert", "<u4"), ("applied", "<u4")])


def read_expert(path):
    """<stem>.expert.bin: per step the step t a mask is held at, the expert's mask and the applied one."""
    data = Path(path).read_bytes()
    magic, n = np.frombuffer(data[:8], "<i4")
    if magic != 0x31584C42:
        raise ValueError(f"not an expert file: {path}")
    return np.frombuffer(data[8:8 + n * EXPERT.itemsize], EXPERT)


def pid_of(i, prefix="A"):
    out = subprocess.run(["pgrep", "-f", f"arena-apps/Brawlhalla{prefix}{i}.app/Contents/MacOS/Brawlhalla"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def read_status_written_at(path, previous_written):
    """Keep the last decoded heartbeat across a partial in-place AIR status write."""
    try:
        return float(json.loads(path.read_text())["written_ms"]) / 1000
    except (OSError, ValueError, KeyError, TypeError):
        return previous_written


def score(header_path):
    """Metrics from the explicitly selected policy/reference fighter perspective."""
    h = json.loads(header_path.read_text())
    res = h["result"]
    ids = h["entity_ids"]
    slot = header_slot(h)
    me, opp = ids[slot], ids[1 - slot]
    rec = np.frombuffer(zlib.decompress(header_path.with_name(header_path.name[:-5] + ".bin.z").read_bytes()),
                        dtype=record_dtype(h))
    rec = rec[rec["t"] >= res["match_start"]]
    alias = h["layout"]["aliases"]

    def col(e, name):
        return rec[f"e{e}_{alias[name]}"].astype(np.float64)

    def gained(e):  # damage only resets to 0 at a KO, so positive steps are damage received
        d = np.diff(col(e, "damage"))
        return float(d[d > 0].sum())

    mask = rec[f"e{me}_{alias['input_mask']}"].astype(np.int64) & 1023
    final = {f["id"]: f for f in res["final"]}
    kos = res.get("kos", [])
    lost, taken = sum(k["id"] == me for k in kos), sum(k["id"] == opp for k in kos)
    me_out, opp_out = final[me]["life_state"] == 7, final[opp]["life_state"] == 7
    ko_damage = {}  # damage just before each KO (the KO record itself is written after damage resets)
    for e in (me, opp):
        dmg = col(e, "damage")
        ko_damage[e] = [float(dmg[max(0, np.searchsorted(rec["t"], k["t"] - 32) - 1)]) for k in kos if k["id"] == e]
    outcome = stock_outcome(me_out, opp_out, taken, lost)
    seconds = len(rec) * 16 / 1000
    level = h["config"]["difficulty"][1 - slot]
    out = {"file": header_path.name, "policy_slot": slot, "level": level, "seed": h["config"].get("forced_seed"), "stage": h["config"].get("stage_requested"),
           "legends": [e["hero"].get("mDisplayName") for e in sorted(h["entities"], key=lambda e: e["id"])],
           "reason": res["reason"], "complete": complete(h), "outcome": outcome,
           "match_points": {"win": 1., "draw": .5, "loss": 0.}[outcome],
           "stocks_taken": taken, "stocks_lost": lost,
           "ko_damage": ko_damage[me], "opponent_ko_damage": ko_damage[opp],
           "self_destructs": sum(d < SELF_DESTRUCT_DAMAGE for d in ko_damage[me]),
           "damage_dealt": gained(opp), "damage_taken": gained(me), "seconds": seconds,
           "input_changes_per_s": float((np.diff(mask) != 0).sum() / max(seconds, 1e-9)),
           "no_input_share": float((mask == 0).mean()), "cadence_ms": sorted(set(np.diff(rec["t"]).tolist())), "real_ms": h["ticks"].get("real_ms"),
           "policy_stats": h.get("policy_stats")}
    out.update(fight_metrics(outcome, taken, lost, out["damage_dealt"], out["damage_taken"]))
    sidecar = header_path.with_name(header_path.name[:-5] + ".policy.npz")
    if sidecar.exists():  # did the game apply the masks the server chose? (chosen at t, held from t + 16)
        z = np.load(sidecar)
        t_rel = rec["t"].astype(np.int64) - res["match_start"]
        held = dict(zip(t_rel.tolist(), mask.tolist()))
        pairs = [(m, held.get(t + 16)) for t, m in zip(z["t"].tolist(), z["mask"].tolist()) if t + 16 in held]
        out["applied_match"] = float(np.mean([a == b for a, b in pairs])) if pairs else None
        out["policy_ms_median"] = float(np.median(z["ms"]))
        out["policy_ms_p95"] = float(np.percentile(z["ms"], 95))
        out["policy_decisions"] = len(z["t"])
        out["entropy_mean"] = float(np.mean(z["entropy"]))
    expert = header_path.with_name(header_path.name[:-5] + ".expert.bin")
    if expert.exists():  # labels: how often the policy held what the bot would have; the log must show the applied mask
        x = read_expert(expert)
        x = x[x["t"] >= res["match_start"]]
        held = dict(zip(rec["t"].tolist(), mask.tolist()))
        logged = [(int(a) & 1023) == held[t] for t, a in zip(x["t"].tolist(), x["applied"].tolist()) if t in held]
        out["expert_mode"] = (h.get("expert") or {}).get("mode")
        out["expert_steps"] = int(len(x))
        out["expert_agreement"] = float(np.mean((x["expert"] & 1023) == (x["applied"] & 1023))) if len(x) else None
        out["expert_logged_match"] = float(np.mean(logged)) if logged else None
    entry = h["config"].get("entry") or {}
    if entry.get("benchmark"):
        from .state_benchmark import validate_header, termination_errors
        out["setup_id"] = entry["setup_id"]
        out["observed_sim_ms"] = int(rec["t"][-1]) - res["match_start"]
        out["setup_checks"] = validate_header(h) + termination_errors(h)
        if len(rec) != h["ticks"]["n"] or int(rec["t"][-1]) != h["ticks"]["last_t"] or int(rec["t"][0]) != res["match_start"]:
            out["setup_checks"].append("raw tick endpoints/count differ from header")
        out["benchmark_valid"] = not out["setup_checks"] and out["cadence_ms"] == [16] and not (h.get("policy_stats") or {}).get("timed_out", False)
        if h.get("policy") and out.get("applied_match") != 1.0:
            out["benchmark_valid"] = False
            out["setup_checks"].append("policy action application did not match every logged decision")
        if h.get("policy") and sidecar.exists():
            with np.load(sidecar) as z:
                meta = json.loads(str(z["meta"]))
                if meta.get("sampling_seed") != entry["policy_rng_seed"]:
                    out["setup_checks"].append("policy sampling seed differs from frozen entry")
                if len(z["t"]) != len(rec) or not np.array_equal(z["t"], rec["t"].astype(np.int64) - res["match_start"]):
                    out["setup_checks"].append("policy decisions do not cover every recorded tick")
            out["benchmark_valid"] = out["benchmark_valid"] and not out["setup_checks"]
    return out


def header_slot(header):
    return int((header.get("config", {}).get("entry") or {}).get("policy_slot", (header.get("policy") or {}).get("entity_index", 0)))


def match_key(entry):
    return (entry.get("seed"), entry.get("policy_slot", 0))


def header_key(header):
    return (header["config"].get("forced_seed"), header_slot(header))


def complete(header):
    """Game over, elimination, or the explicit benchmark simulation-time cap."""
    res = header.get("result") or {}
    benchmark = (header.get("config", {}).get("entry") or {}).get("benchmark")
    if benchmark:
        from .state_benchmark import termination_errors
        return not termination_errors(header)
    return res.get("reason") == "game_over" or any(f.get("life_state") == 7 for f in res.get("final", []))


def summarize(rows):
    def mean(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(float(np.mean(vals)), 3) if vals else None
    n = len(rows)
    return {"matches": n, "wins": sum(r["outcome"] == "win" for r in rows),
            "losses": sum(r["outcome"] == "loss" for r in rows), "draws": sum(r["outcome"] == "draw" for r in rows),
            "match_score": round(sum(1 if r["outcome"] == "win" else .5 if r["outcome"] == "draw" else 0 for r in rows) / n, 3) if n else None,
            "win_rate": round(sum(r["outcome"] == "win" for r in rows) / n, 3) if n else None,
            "self_destruct_share": round(sum(r["self_destructs"] for r in rows) / max(sum(r["stocks_lost"] for r in rows), 1), 3)
            if n else None,
            "ko_damage_median": round(float(np.median([d for r in rows for d in r["ko_damage"]])), 1)
            if any(r["ko_damage"] for r in rows) else None,
            **{k: mean(k) for k in ("stocks_taken", "stocks_lost", "self_destructs", "damage_dealt", "damage_taken",
                                    "seconds", "input_changes_per_s", "no_input_share", "applied_match", "entropy_mean",
                                    "expert_agreement", "expert_logged_match")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--reference", action="store_true", help="Bot of --as-level instead of the policy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8])
    parser.add_argument("--matches", type=int, default=10, help="Matches per level")
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--first", type=int, default=1, help="First copy number (copies first .. first + instances - 1)")
    parser.add_argument("--as-level", type=int, default=8)
    parser.add_argument("--mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0, help="Schedule seed (same seed = same matches)")
    parser.add_argument("--schedule-file", type=Path,
                        help="Play these schedule entries (a schedule.json list) instead of generating them")
    parser.add_argument("--fps", type=int, default=1000, help="Maximum arena frames per second; simulation remains 16 ms")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per policy server")
    parser.add_argument("--fast-cpu", action="store_true", help="Use the memory-mapped, single-thread v6 evaluation bridge")
    parser.add_argument("--device", default="cpu", help="Policy server device: cpu or mps (the Mac GPU)")
    parser.add_argument("--resume", action="store_true",
                        help="Continue a stopped run in --out: keep the copies' finished matches, play only the rest")
    parser.add_argument("--save-replays", action="store_true")
    parser.add_argument("--stop-file", type=Path,
                        help="Stop cleanly once this file exists: the copies stop, finished matches are kept and reported")
    parser.add_argument("--stall-seconds", type=float, default=120)
    parser.add_argument("--max-restarts", type=int, default=5, help="Per copy, for freezes or crashes")
    parser.add_argument("--recycle", type=int, default=0,
                        help="Relaunch each copy after this many matches (0: never). The copies leak memory and slow down "
                             "with age (about 400 MB to 1.5 GB and half the speed in 4 h); a relaunch is not a restart")
    parser.add_argument("--dump-features", action="store_true", help="Policy servers also save live features and ids")
    parser.add_argument("--first-four-powers", action="store_true", help="Record v6 evaluation ticks exceeding four active powers")
    parser.add_argument("--prefix", default="A", help="Arena copy prefix: A (evaluation build), D (expert-label build)")
    parser.add_argument("--expert", action="store_true", help="Also save the policy fighter's own bot's masks (labels)")
    parser.add_argument("--expert-drives", action="store_true",
                        help="The policy fighter's own bot plays (control); the policy is still asked every step")
    parser.add_argument("--expert-clear", type=int, default=1,
                        help="Labels: drop the bot's queued attack after this many presses the policy didn't follow (0: keep)")
    args = parser.parse_args()
    env = {**os.environ, "ARENA_PREFIX": args.prefix}
    if args.fast_cpu and (args.reference or args.device != "cpu" or args.threads != 1):
        parser.error("--fast-cpu requires a policy, --device cpu and --threads 1")
    server_module = "brawl_lab.state_play_cpu" if args.fast_cpu else "brawl_lab.state_play"
    if not args.reference and not args.checkpoint:
        raise SystemExit("Give a checkpoint, or --reference")
    if (args.expert or args.expert_drives) and (args.reference or args.prefix == "A"):
        raise SystemExit("--expert needs the policy and the expert-label build (e.g. --prefix D)")
    copies = range(args.first, args.first + args.instances)
    if any(pid_of(i, args.prefix) for i in copies):
        raise SystemExit(f"arena copies already running; stop them first (ARENA_PREFIX={args.prefix} data/game-mod/scripts/arena.sh stop)")
    if args.resume and not (args.out / "schedule.json").exists():
        raise SystemExit(f"--resume: no earlier run in {args.out}")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    checkpoint = None
    if args.checkpoint:  # snapshot, so a training run rewriting the file cannot change the evaluation midway
        checkpoint = args.out / ("policy-" + args.checkpoint.name)
        if not (args.resume and checkpoint.exists()):
            shutil.copy2(args.checkpoint, checkpoint)
    if args.schedule_file:
        plan = json.loads(args.schedule_file.read_text())
        if not isinstance(plan, list):
            raise SystemExit("schedule-file must be an executable list, not a bank specification")
        args.levels = sorted({e["difficulty"][1 - e.get("policy_slot", 0)] for e in plan})
    else:
        plan = schedule(args.levels, args.matches, args.as_level, args.seed)
    (args.out / "schedule.json").write_text(json.dumps(plan, indent=1))
    servers, started, launched, restarts, batch = {}, time.time(), {}, {}, {}
    last_status_written = {}
    parts = {i: plan[k::args.instances] for k, i in enumerate(copies) if plan[k::args.instances]}

    def folder(i):
        return ARENA / f"BrawlhallaAir{args.prefix}{i}"

    def finished_in(directory):
        seeds = set()
        for header in directory.glob("*.json"):
            try:
                h = json.loads(header.read_text())
            except (OSError, ValueError):
                continue
            if complete(h):
                seeds.add(header_key(h))
        return seeds

    def finished(i):
        return finished_in(folder(i) / "matches")

    plan_seeds = {match_key(e) for e in plan}
    # --resume: this run's own finished matches count too. A run on the same copies in between (an evaluation) moves
    # the copy's matches away, and the copy alone would then replay them all (Oct 31: 2,883 replayed matches).
    done_before = finished_in(args.out / "matches") if args.resume else set()

    def keep_errors(i):
        log = folder(i) / "errors.log"
        if log.exists():
            with open(args.out / f"errors-{args.prefix}{i}.log", "a") as out:
                out.write(f"--- copy {args.prefix}{i}, launch {restarts.get(i, 0) + 1}\n" + log.read_text())
            log.unlink()

    def launch(i, entries):
        if args.recycle:
            entries = entries[:args.recycle]
        batch[i] = {match_key(e) for e in entries}
        d = folder(i)
        for name in ("STOP", "status.json"):
            (d / name).unlink(missing_ok=True)
        cfg = {"enabled": True, "matches": len(entries), "lives": 3, "mode": "1v1StockRanked", "boot_delay_ms": 15000,
               "boot_rescue_ms": 5000, "end_delay_ms": 1000, "exit_when_done": True, "schedule": entries,
               "save_replays": args.save_replays,
               # matches advance one step per frame, so a stall in real time never changes the game; the in-game
               # watchdog (default 10 s without a tick) only throws matches away under load. Freezes are still caught
               # by --stall-seconds (status file age) below.
               "watchdog_real_ms": 60000}
        if any(e.get("benchmark") for e in entries):
            limits = {e["match_limit_ms"] for e in entries}
            if len(limits) != 1:
                raise ValueError("one match limit is required per launch")
            cfg["max_match_sim_ms"] = limits.pop()
        if not args.reference:  # a fresh server per launch, so no history carries over from an aborted match
            cfg["policy"] = {"entity_index": 0, "timeout_ms": 5000, "expert": args.expert, "expert_drives": args.expert_drives,
                             "expert_clear": args.expert_clear}
            if i in servers:
                servers[i].terminate()
                try:
                    servers[i].wait(20)
                except subprocess.TimeoutExpired:
                    servers[i].kill()
            log = open(args.out / f"server-{args.prefix}{i}.log", "a")
            servers[i] = subprocess.Popen(
                [sys.executable, "-m", server_module, "--bridge", str(d / "policy"), "--checkpoint", str(checkpoint),
                 "--as-level", str(args.as_level), "--mode", args.mode, "--temperature", str(args.temperature),
                 "--seed", str(args.seed), "--threads", str(args.threads), "--device", args.device]
                + (["--dump-features"] if args.dump_features else [])
                + (["--first-four-powers"] if args.first_four_powers else []),
                cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        (d / "autoplay.json").write_text(json.dumps(cfg))
        # One step per frame in matches: the warp clock never lets game time fall behind real time, so when the
        # policy makes steps slower than 16 ms each frame must run more steps than the last, until one frame takes
        # minutes and the copy looks frozen. Lockstep matches don't depend on pacing, so results are the same.
        (d / "warp.json").write_text(json.dumps({"speed": 1000, "max_ms_per_frame": 1000, "per_step_think": True,
                                                 "step_per_frame": True, "headless": True, "mute": True, "fps": args.fps,
                                                 "log": True, "hide_window": True}))
        time.sleep(3)
        subprocess.run([str(GAME_MOD / "scripts" / "arena.sh"), "start", str(i), str(i)], capture_output=True, env=env, check=True)
        launched[i] = time.time()
        last_status_written[i] = launched[i]

    owned = []
    prepared = []
    try:
        for i in parts:
            if args.stop_file and args.stop_file.exists():
                break
            prepared.append(i)
            d = folder(i)
            d.mkdir(parents=True, exist_ok=True)
            (d / "errors.log").unlink(missing_ok=True)
            if args.resume:  # the finished matches stay; a match cut off by the stop is played again
                done = finished(i) | done_before  # once: it reads every match header of the copy
                parts[i] = [e for e in parts[i] if match_key(e) not in done]
                print(f"{args.prefix}{i} resuming: {len(parts[i])} matches left", flush=True)
                if not parts[i]:
                    continue
            elif (d / "matches").exists():  # keep earlier matches, but out of this run's way
                dest = ARENA.parent / "arena-archive" / f"{args.prefix}{i}-{int(started)}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d / "matches"), dest)
            owned.append(i)
            launch(i, parts[i])
            time.sleep(2)
        while True:
            if args.stop_file and args.stop_file.exists():
                print(f"{args.stop_file} exists: stopping", flush=True)
                break
            busy = False
            for i, part in parts.items():
                done = finished(i)  # once per pass, not once per entry (that was a full core per run)
                left = [e for e in part if match_key(e) not in done]
                pid = pid_of(i, args.prefix)
                if not left:
                    continue
                busy = True
                if not pid and args.recycle and batch.get(i) and batch[i] <= done:
                    print(f"{args.prefix}{i} played its batch of {len(batch[i])}: relaunching it on its {len(left)} "
                          "remaining matches", flush=True)
                    keep_errors(i)
                    launch(i, left)
                    continue
                if pid:
                    last_status_written[i] = read_status_written_at(
                        folder(i) / "status.json", last_status_written[i])
                    age = time.time() - last_status_written[i]
                    if time.time() - launched[i] < 180 or age < args.stall_seconds:
                        continue
                    why = f"stalled ({age:.0f} s without a status update)"
                elif time.time() - launched[i] < 90:
                    continue  # still starting up
                else:
                    why = "exited with matches left"
                if restarts.get(i, 0) >= args.max_restarts:
                    print(f"{args.prefix}{i} {why}; giving up after {args.max_restarts} restarts, {len(left)} matches not played", flush=True)
                    parts[i] = []
                    if pid:
                        subprocess.run(["kill", "-KILL", str(pid)], capture_output=True)
                    continue
                print(f"{args.prefix}{i} {why}: restarting it on its {len(left)} remaining matches", flush=True)
                if pid:
                    subprocess.run(["kill", "-KILL", str(pid)], capture_output=True)
                    time.sleep(3)
                keep_errors(i)
                restarts[i] = restarts.get(i, 0) + 1
                launch(i, left)
            if not busy and not any(pid_of(i, args.prefix) for i in parts):
                break
            time.sleep(10)
    finally:
        for i in owned:  # only this run's copies (arena.sh stop would stop every copy of the prefix)
            (folder(i) / "STOP").touch()
            cfg_path = folder(i) / "autoplay.json"
            if not cfg_path.exists():
                continue
            cfg = json.loads(cfg_path.read_text())
            cfg["enabled"] = False
            cfg_path.write_text(json.dumps(cfg))
        for _ in range(20):
            if not any(pid_of(i, args.prefix) for i in owned):
                break
            time.sleep(1)
        for i in owned:
            if pid_of(i, args.prefix):
                subprocess.run(["kill", "-KILL", str(pid_of(i, args.prefix))], capture_output=True)
        for s in servers.values():
            s.terminate()
            try:
                s.wait(20)
            except subprocess.TimeoutExpired:
                s.kill()
        for i in owned:
            keep_errors(i)
    dest = args.out / "matches"
    dest.mkdir(exist_ok=True)
    for i in prepared:  # this run's matches from the copies' folders (not another run's left there: --resume keeps them)
        for header in sorted((folder(i) / "matches").glob("*.json")):
            try:
                seed = header_key(json.loads(header.read_text()))
            except (OSError, ValueError, KeyError):
                seed = None
            if seed is not None and seed not in plan_seeds:
                continue
            for f in header.parent.glob(header.name[:-5] + ".*"):
                shutil.copy2(f, dest / f.name)
    rows, seen = [], set()
    for header in sorted(dest.glob("*.json")):  # every session of the run, each match once
        try:
            r = score(header)
        except (OSError, KeyError, ValueError, zlib.error) as error:
            rows.append({"file": header.name, "error": f"{type(error).__name__}: {error}"})
            continue
        if r.get("complete"):
            key = (r["seed"], r["policy_slot"])
            if key in seen:  # played twice (resumes before Nov 1 replayed matches): count it once
                continue
            seen.add(key)
        rows.append(r)
    ok = [r for r in rows if "error" not in r and r["complete"] and r.get("benchmark_valid", True)]
    report = {"policy_server": None if args.reference else server_module, "checkpoint": str(args.checkpoint) if args.checkpoint else None, "reference": args.reference,
              "prefix": args.prefix, "expert": "drives" if args.expert_drives else ("labels" if args.expert else None),
              "expert_clear": args.expert_clear if args.expert else None,
              "as_level": args.as_level, "mode": args.mode, "temperature": args.temperature, "seed": args.seed,
              "wall_seconds": round(time.time() - started), "planned": len(plan), "complete": len(ok),
              "restarts": restarts,
              "overall": summarize(ok),
              "by_level": {LEVELS.get(level, str(level)): summarize([r for r in ok if r["level"] == level])
                           for level in args.levels},
              "matches": rows}
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("overall", "by_level", "wall_seconds", "planned", "complete", "restarts")},
                     indent=1))


if __name__ == "__main__":
    main()
