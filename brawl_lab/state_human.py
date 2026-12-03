"""Play a state-policy checkpoint yourself: a visible, real-time arena copy where you are one fighter on the keyboard.

The copy (P1, data/game-mod/arena-apps/BrawlhallaP1.app, id BrawlhallaAirP1) runs the human-play arena build
(data/game-mod/scripts/make_arena_human.py on top of recorder-arena-v3): offline, sandboxed and logged like the eval
copies, but with one O6p slot a local player on the keyboard (your keybinds from the official game's Local Store,
copied at setup) and the other the policy, through the same lockstep bridge (brawl_lab.state_play). The game runs at
1x with sound; the policy takes about 3.4 ms per tick (29M v5 on the Mac GPU), so it keeps up with real time.
Matches run back to back with random seeds until you press Ctrl-C here or quit the game (Cmd-Q). Each finished
match prints a line (result, stocks, damage, time), and its files (log, header, the policy's per-tick choices in
.policy.npz) are copied to runs/human/<session>/matches: on-policy matches against an unseen opponent.

Needs Steam running (it starts it if not). The copy is set up on first use (or with --setup):
  ARENA_PREFIX=P ARENA_SWF=data/game-mod/work-human/arena.swf ARENA_DOCK=1 ARENA_WIDTH=1280 ARENA_HEIGHT=720 \\
      data/game-mod/scripts/arena.sh setup 1 1
Build of that SWF (once): make_arena_human.py recorder-arena-v3/BrawlLabRecorder.as recorder-arena-human/BrawlLabRecorder.as,
then REC=.../recorder-arena-human/BrawlLabRecorder.as ARENA_WORK=data/game-mod/work-human build_patch_arena.sh.

Usage: uv run python -m brawl_lab.state_human [CKPT] [--legend Bodvar] [--opponent-legend Ada] [--stage SmallFortress]
       uv run python -m brawl_lab.state_human --bot 8          (the Chosen bot instead of a checkpoint, for comparison)
       uv run python -m brawl_lab.state_human --list-legends   (names the copy found at its last boot)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import unicodedata
import zlib
from pathlib import Path

from .state_arena import ARENA, GAME_MOD, REPO, STAGES, score
from .state_stats import LEVELS

DEFAULT_CHECKPOINT = REPO / "runs" / "modal" / "v5-512x8" / "policy-best.pt"
PREFIX, INDEX = "P", 1
COPY = f"{PREFIX}{INDEX}"
APP = GAME_MOD / "arena-apps" / f"Brawlhalla{COPY}.app"
SWF = GAME_MOD / "work-human" / "arena.swf"
STATE = ARENA / f"BrawlhallaAir{COPY}"
ARENA_SH = GAME_MOD / "scripts" / "arena.sh"
ENV = {**os.environ, "ARENA_PREFIX": PREFIX}
POLICY_SLOT, HUMAN_SLOT = 0, 1  # O6p slots; entity ids follow slot order, so the policy is entity index 0


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def game_pid():
    out = subprocess.run(["pgrep", "-f", f"arena-apps/Brawlhalla{COPY}.app/Contents/MacOS/Brawlhalla"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def steam_running():
    return any(subprocess.run(["pgrep", flag, pattern], capture_output=True).returncode == 0
               for flag, pattern in (("-x", "steam_osx"), ("-f", "Steam.app/Contents/MacOS")))


def setup():
    if not SWF.exists():
        raise SystemExit(f"{SWF} is missing: build it first (see the module docstring)")
    print(f"setting up copy {COPY} with {SWF.name} {sha256(SWF)[:12]}", flush=True)
    subprocess.run([str(ARENA_SH), "setup", str(INDEX), str(INDEX)], check=True,
                   env={**ENV, "ARENA_SWF": str(SWF), "ARENA_DOCK": "1", "ARENA_WIDTH": "1280", "ARENA_HEIGHT": "720"})


def pool():
    """The legend picker's pool as the copy found it at its last boot: [{"name": mHeroName, "display": ...}]."""
    try:
        return json.loads((STATE / "discovery.json").read_text()).get("legends") or []
    except (OSError, ValueError):
        return []


def fold(name):
    """BÖDVAR, Bodvar and bödvar alike: accents dropped, case and punctuation ignored."""
    ascii_name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return "".join(ch for ch in ascii_name.lower() if ch.isalnum())


def resolve(name):
    """The game's internal name (mHeroName) for a legend given by either name; the game matches it exactly."""
    if name == "random" or not pool():
        return name  # before the first boot there is no list: the game looks the name up itself
    for entry in pool():
        if fold(name) in (fold(entry["display"]), fold(entry["name"])):
            return entry["name"]
    raise SystemExit(f"no legend named {name}; one of: {', '.join(legends())}")


def legends():
    names = sorted({entry["display"].title() for entry in pool() if entry.get("display")})
    if not names:
        raise SystemExit(f"no legend list yet: it is written when {COPY} starts its first match")
    return names


def describe(row, header, policy_name):
    """One line from the human's side; score() measures entity index 0, the policy fighter."""
    you, them = row["legends"][HUMAN_SLOT].title(), row["legends"][POLICY_SLOT].title()
    outcome = {"win": "LOSS", "loss": "WIN", "draw": "DRAW"}[row["outcome"]]
    if not row["complete"]:
        outcome = f"unfinished ({row['reason']})"
    minutes, seconds = divmod(int(row["seconds"]), 60)
    return (f"{outcome:5s} you ({you}) {row['stocks_lost']}-{row['stocks_taken']} {policy_name} ({them}) on "
            f"{header['config'].get('stage_requested') or header['level'].get('mDisplayName')}: "
            f"damage {row['damage_taken']:.0f} dealt, {row['damage_dealt']:.0f} taken; {minutes}:{seconds:02d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--bot", type=int, help="Play the game's bot of this level instead (3 Weak ... 8 Chosen)")
    parser.add_argument("--legend", default="random", help="Your legend (name as in the game; default random)")
    parser.add_argument("--opponent-legend", default="random", help="The policy's legend (default random)")
    parser.add_argument("--stage", default="random", help=f"Stage name, or random among the 1v1 stages: {', '.join(STAGES)}")
    parser.add_argument("--lives", type=int, default=3)
    parser.add_argument("--matches", type=int, default=0, help="Stop after this many (default 0: until you quit)")
    parser.add_argument("--as-level", type=int, default=8, help="Style token for the policy (8 = Chosen, as in evals)")
    parser.add_argument("--mode", choices=["sample", "argmax"], default="sample")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="mps", help="Policy server device (mps: the Mac GPU; cpu is too slow for 1x)")
    parser.add_argument("--mute", action="store_true")
    parser.add_argument("--setup", action="store_true", help="Recreate the copy's app bundle before playing")
    parser.add_argument("--list-legends", action="store_true")
    parser.add_argument("--out", type=Path, help="Session folder (default runs/human/<date-time>)")
    args = parser.parse_args()
    if args.list_legends:
        print("\n".join(legends()))
        return
    legend, opponent_legend = resolve(args.legend), resolve(args.opponent_legend)
    if args.stage != "random" and args.stage not in STAGES:
        print(f"note: {args.stage} is not one of the 13 1v1 stages the policy was trained on", flush=True)
    if game_pid():
        raise SystemExit(f"{COPY} is already running; quit it first (ARENA_PREFIX={PREFIX} {ARENA_SH} stop)")
    if args.setup or not APP.exists() or sha256(APP / "Contents" / "Resources" / "BrawlhallaAir.swf") != sha256(SWF):
        setup()
    if not steam_running():
        print("starting Steam (the copy stays offline; Steam only has to be running)", flush=True)
        subprocess.run(["open", "-g", "-a", "Steam"], check=True)
        deadline = time.time() + 120
        while not steam_running() and time.time() < deadline:
            time.sleep(1)
        if not steam_running():
            raise SystemExit("Steam did not start; start it and run again")
        time.sleep(10)  # let it finish logging in before the copy's SteamAPI_Init
    use_policy = args.bot is None
    if use_policy and not args.checkpoint.exists():
        raise SystemExit(f"no checkpoint at {args.checkpoint}")
    out = args.out or REPO / "runs" / "human" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    opponent = (f"{args.checkpoint.parent.name}/{args.checkpoint.stem}" if use_policy
                else f"{LEVELS.get(args.bot, args.bot)} bot")

    STATE.mkdir(parents=True, exist_ok=True)
    for name in ("STOP", "status.json", "errors.log"):
        (STATE / name).unlink(missing_ok=True)
    if (STATE / "matches").exists():  # earlier matches stay, out of this session's way
        dest = ARENA.parent / "arena-archive" / f"{COPY}-{int(time.time())}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(STATE / "matches"), dest)
    level = args.as_level if use_policy else args.bot
    autoplay = {"enabled": True, "matches": args.matches, "lives": args.lives, "mode": "1v1StockRanked",
                "stages": [args.stage] if args.stage != "random" else STAGES, "difficulty": [[level], [level]],
                "boot_delay_ms": 15000, "boot_rescue_ms": 5000, "exit_when_done": True,
                "end_delay_ms": 300,  # at 1x the game's own results screen tears the match down about 450 ms after the end
                "watchdog_real_ms": 24 * 3600 * 1000,  # pausing the game stops ticks; never restart the match for it
                "max_match_sim_ms": 1800000, "save_replays": False,
                "human": {"slot": HUMAN_SLOT, "legend": legend}, "bot_legend": opponent_legend}
    if use_policy:
        autoplay["policy"] = {"entity_index": POLICY_SLOT, "timeout_ms": 30000}
    (STATE / "autoplay.json").write_text(json.dumps(autoplay))
    (STATE / "warp.json").write_text(json.dumps({"speed": 1, "max_ms_per_frame": 48, "per_step_think": True,
                                                 "headless": False, "mute": args.mute, "fps": 0, "log": True,
                                                 "hide_window": False, "step_per_frame": False}))
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "copy": COPY, "swf_sha256": sha256(SWF),
               "checkpoint": str(args.checkpoint) if use_policy else None,
               "checkpoint_sha256": sha256(args.checkpoint) if use_policy else None, "bot": args.bot,
               "autoplay": autoplay, "mode": args.mode, "temperature": args.temperature, "device": args.device}
    (out / "session.json").write_text(json.dumps(session, indent=1))

    server = None
    if use_policy:
        print(f"loading {opponent} on {args.device} ...", flush=True)
        log = open(out / "server.log", "w")
        server = subprocess.Popen(
            [sys.executable, "-m", "brawl_lab.state_play", "--bridge", str(STATE / "policy"), "--checkpoint",
             str(args.checkpoint), "--as-level", str(args.as_level), "--mode", args.mode, "--temperature",
             str(args.temperature), "--seed", str(int(time.time())), "--device", args.device, "--warmup"],
            cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + 300
        while '"ready"' not in (out / "server.log").read_text():  # loaded and compiled: no stall on the first tick
            if server.poll() is not None or time.time() > deadline:
                raise SystemExit("policy server failed:\n" + (out / "server.log").read_text()[-3000:])
            time.sleep(0.5)
    subprocess.run([str(ARENA_SH), "start", str(INDEX), str(INDEX)], check=True, env=ENV, capture_output=True)
    print(f"{COPY} is starting; the first match begins about 20 s after the menu appears and the window comes to the "
          f"front. You are slot {HUMAN_SLOT + 1} ({args.legend}), {opponent} is slot {POLICY_SLOT + 1} "
          f"({args.opponent_legend}). Ctrl-C here or Cmd-Q in the game to stop.", flush=True)

    seen, results, errors_read, activated, launched = set(), [], 0, False, time.time()

    def report():
        for header_path in sorted((STATE / "matches").glob("*.json")):
            if header_path.name in seen or not header_path.with_name(header_path.name[:-5] + ".bin.z").exists():
                continue
            try:
                header = json.loads(header_path.read_text())
                row = score(header_path)
            except (OSError, KeyError, ValueError, TypeError, IndexError, zlib.error):
                continue  # still being written
            seen.add(header_path.name)
            if row["seconds"] >= 1:
                results.append(row)
                print(describe(row, header, opponent), flush=True)

    try:
        while True:
            if not game_pid() and time.time() - launched > 30:
                break
            if server is not None and server.poll() is not None:
                print("policy server exited:\n" + (out / "server.log").read_text()[-2000:], flush=True)
                break
            try:
                status = json.loads((STATE / "status.json").read_text())
            except (OSError, ValueError):
                status = {}
            if not activated and status.get("state") == 1 and game_pid():  # first match: window to the front
                activated = True
                subprocess.run(["osascript", "-e", 'tell application "System Events" to set frontmost of '
                                f"(first process whose unix id is {game_pid()}) to true"], capture_output=True)
            try:
                lines = (STATE / "errors.log").read_text().splitlines()
            except OSError:
                lines = []
            for line in lines[errors_read:]:  # an entry is a dated line, then the error and its stack
                if line[:3] in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun") and "boot_rescue" not in line:
                    print(f"[game] {line[:300]}", flush=True)
            errors_read = len(lines)
            report()
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nstopping ...", flush=True)
    finally:
        subprocess.run([str(ARENA_SH), "stop"], env=ENV, capture_output=True)
        report()
        if server is not None:
            server.terminate()
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
        dest = out / "matches"
        dest.mkdir(exist_ok=True)
        for f in (STATE / "matches").glob("*") if (STATE / "matches").exists() else []:
            shutil.copy2(f, dest / f.name)
        for f in ("errors.log", "status.json"):
            if (STATE / f).exists():
                shutil.copy2(STATE / f, out / f)
    finished = [r for r in results if r["complete"]]
    if finished:
        wins = sum(r["outcome"] == "loss" for r in finished)
        print(f"you won {wins} of {len(finished)} finished matches ({100 * wins / len(finished):.0f}%) against "
              f"{opponent}; matches saved in {out}", flush=True)
    else:
        print(f"no finished matches; session files in {out}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
