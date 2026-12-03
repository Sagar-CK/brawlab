"""A scripted player for the human slot of brawl_lab.state_human: hand-written rules that play through the keyboard.

It reads both fighters' state every tick from the policy bridge's request file (req.bin, which the game writes each
16 ms step for the policy server; read-only here) and holds keys in the game window through tools/keyhold (events
to the game process only, only while it is frontmost; a physical Escape stops it), so it plays exactly like a
person at the keyboard: same keybinds, same input path, about a frame of reaction delay. Default keybinds (checked
by pressing each key and reading the held mask): arrows move, Up also jumps, space jumps, c light, x heavy, z dodge,
v throw or pick up.

The rules: recover toward the stage (air jumps, then up-heavy; directional air dodge when far), hold toward the
middle in hitstun, pick up weapons when the opponent is far, spot-dodge some of the opponent's moves up close, side,
neutral and down lights in range and side heavy once the opponent has 130 damage, jump at an opponent above, and
edge-guard from the ledge instead of following off stage. It knows one stage's ground at a time from
data/state/stage_geometry.json (the longest flat hard edge), so play it on a single flat stage (SmallBrawlhaven).
Each tick's keys and both fighters' positions are saved to <out>/scripted-<match>.npz.

Usage: (terminal 1) uv run python -m brawl_lab.state_human --stage SmallBrawlhaven
       (terminal 2) uv run python -m brawl_lab.state_scripted [--out runs/human/SESSION]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .state_arena import REPO
from .state_human import STATE, game_pid
from .state_play import parse

KEYHOLD = REPO / ".build" / "keyhold"
GEOMETRY = REPO / "data" / "state" / "stage_geometry.json"
ACTIVE = (0, 5, 6)  # life states with control (5 is the post-respawn invulnerable phase)


def ground(stage):
    """(left, right, top y) of the stage's main ground: its longest flat hard edge (y grows downward)."""
    geometry = json.loads(GEOMETRY.read_text())
    key = next((k for k in geometry if k.lower().replace(" ", "") == stage.lower().replace(" ", "")
                or k.lower() == "small" + stage.lower().replace(" ", "")), None)
    if key is None:
        raise SystemExit(f"no geometry for stage {stage!r}")
    flat = [c for c in geometry[key]["collisions"] if c["type"] in ("HardCollision", "NoSlideCollision")
            and abs(c["y1"] - c["y2"]) < 1]
    best = max(flat, key=lambda c: abs(c["x2"] - c["x1"]))
    return min(best["x1"], best["x2"]), max(best["x1"], best["x2"]), best["y1"]


class Rules:
    def __init__(self, stage_ground, seed=0):
        self.L, self.R, self.G = stage_ground
        self.mid = (self.L + self.R) / 2
        self.rng = np.random.default_rng(seed)
        self.taps, self.ready_at, self.tick = {}, {}, 0

    def ready(self, key):
        return self.tick >= self.ready_at.get(key, -1)

    def tap(self, keys, hold=3, gap=8):
        """Press keys together for `hold` ticks; none of them is pressed again for `gap` ticks after."""
        if all(self.ready(k) for k in keys):
            for k in keys:
                self.taps[k] = hold
                self.ready_at[k] = self.tick + hold + gap
            return True
        return False

    def toward(self, x_from, x_to):
        return "right" if x_to > x_from else "left"

    def step(self, r):
        self.tick = r["t"] // 16
        move = self.decide(r)
        keys = {k for k, n in self.taps.items() if n > 0}
        self.taps = {k: n - 1 for k, n in self.taps.items() if n > 1}
        if move and not ({"left", "right", "down", "z"} & keys):
            keys.add(move)  # a tap's own direction (side attack, directional dodge) wins over walking
        return keys

    def decide(self, r):
        mi, oi = 1 - r["index"], r["index"]
        me, op = r["entities"][mi], r["entities"][oi]
        cm = dict(zip(r["column_names"], r["columns"][mi]))
        co = dict(zip(r["column_names"], r["columns"][oi]))
        x, y, vx, vy, life = me[2], me[3], me[4], me[5], me[7]
        ox, oy, odamage, olife = op[2], op[3], op[6], op[7]
        L, R, G, mid = self.L, self.R, self.G, self.mid
        if life not in ACTIVE:
            return None
        airborne, in_move = cm["airborne"] > 0, cm["in_move"] > 0
        home = self.toward(x, mid)
        if cm["stun_state"] == 2:
            return home  # hitstun: drift toward the middle
        if x < L - 5 or x > R + 5 or y > G + 10:  # off stage: get back
            near_ledge_height = y > G - 200
            if vy > -8 and near_ledge_height:  # two air jumps, then the recovery (up-heavy), then any jump left
                if cm["air_jumps"] < 2:
                    self.tap({"space"}, 4, 12)
                elif cm["recovery_used"] == 0:
                    self.tap({"up", "x"}, 4, 40)
                elif cm["air_jumps"] < 3:
                    self.tap({"space"}, 4, 12)
            edge = L if x < L else R
            if abs(x - edge) > 700 and vy > 0 and cm["dodge_wait"] == 0:
                self.tap({"z", home}, 3, 90)  # directional air dodge toward the stage
            return home

        dx, dy = ox - x, oy - y
        adx = abs(dx)
        at_op = self.toward(x, ox)
        op_hittable = olife in ACTIVE and co["respawn_invuln_ms"] <= 0
        op_off = ox < L - 5 or ox > R + 5 or oy > G + 10

        def walk(target, slack=40):
            if abs(target - x) < slack:
                return None
            d = self.toward(x, target)
            if not airborne and ((d == "left" and x < L + 60) or (d == "right" and x > R - 60)):
                return None  # never walk off the ledge
            return d

        if op_hittable and co["in_move"] > 0 and adx < 220 and abs(dy) < 200 and not in_move \
                and cm["dodge_wait"] == 0 and self.rng.random() < 0.2:
            self.tap({"z"}, 3, 30)  # spot dodge
            return None
        if cm["held_kind"] == 0 and (not op_hittable or adx > 400):
            items = r["world"]["items"] if r.get("world") else np.zeros((0, 19))
            # item rows: present, item_id, state (0 resting), x, y, vx, vy, thrower, ...
            resting = [(it[3], it[4]) for it in items if it[0] > 0 and it[2] == 0 and L + 40 < it[3] < R - 40]
            if resting:
                ix, iy = min(resting, key=lambda p: abs(p[0] - x))
                if abs(ix - x) < 70 and abs(iy - y) < 120:
                    self.tap({"v"}, 3, 20)
                return walk(ix, 20)
        if not op_hittable:
            return walk(mid, 120)
        if op_off:  # edge-guard from the ledge
            ledge = L + 80 if ox < mid else R - 80
            if adx < 180 and abs(dy) < 170 and not in_move:
                self.tap({at_op, "c"} if adx > 60 else {"down", "c"}, 3, 12)
            return walk(ledge, 30)
        if adx < 170 and abs(dy) < 110 and not in_move:
            if odamage >= 130 and not airborne:
                if self.tap({at_op, "x"}, 4, 28):  # side heavy (a side signature with a weapon)
                    return None
            p = self.rng.random()
            if adx > 90 or p < 0.5:
                self.tap({at_op, "c"}, 3, 10)  # side light
            elif p < 0.75:
                self.tap({"c"}, 3, 10)  # neutral light
                return None
            else:
                self.tap({"down", "c"}, 3, 10)  # down light
            return None
        if dy < -130 and adx < 220 and not airborne:
            self.tap({"space"}, 4, 20)  # jump at an opponent above
        elif airborne and -40 > dy > -260 and adx < 150 and not in_move:
            self.tap({"c"}, 3, 10)  # neutral air light
        return walk(ox, 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, help="Where to save per-match key logs (default runs/human/scripted)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--wait", type=float, default=300, help="Seconds to wait for a match to start")
    args = parser.parse_args()
    out = args.out or REPO / "runs" / "human" / "scripted"
    out.mkdir(parents=True, exist_ok=True)
    if not KEYHOLD.exists():
        raise SystemExit(f"build it first: swiftc -O tools/keyhold/keyhold.swift -o {KEYHOLD}")
    deadline = time.time() + args.wait
    while True:  # a match is running once the game writes requests
        try:
            if game_pid() and json.loads((STATE / "status.json").read_text()).get("state") == 1 \
                    and (STATE / "policy" / "req.bin").stat().st_size > 0:
                break
        except (OSError, ValueError):
            pass
        if time.time() > deadline:
            raise SystemExit("no match started; start brawl_lab.state_human first")
        time.sleep(0.5)
    keyhold = subprocess.Popen([str(KEYHOLD), str(game_pid())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, bufsize=1)

    def send(line, reply=False):
        try:
            keyhold.stdin.write(line + "\n")
            keyhold.stdin.flush()
        except BrokenPipeError:
            raise SystemExit("stopped: keyhold exited (Escape pressed?)")
        if reply:
            answer = keyhold.stdout.readline().strip()
            if answer == "escape" or not answer:
                raise SystemExit("stopped: Escape pressed")
            return answer

    print("focus:", send("focus", True), flush=True)
    req = os.open(STATE / "policy" / "req.bin", os.O_RDONLY)
    rules, match, last_seq, last_keys, log = None, None, None, None, None
    stage_ground, front, checked = None, True, time.time()

    def save():
        if log and log["t"]:
            np.savez_compressed(out / f"scripted-m{match[0]:06d}-{int(match[1])}.npz",
                                **{k: np.array(v) for k, v in log.items()})

    try:
        while game_pid():
            if time.time() - checked > 1:
                checked = time.time()
                now_front = send("front?", True) == "front"
                if now_front != front:
                    front = now_front
                    print("playing" if front else "the game lost focus: click its window to let me play", flush=True)
            request = parse(os.pread(req, 4096, 0))
            if request is None or request["seq"] == last_seq:
                time.sleep(0.001)
                continue
            last_seq = request["seq"]
            key = (request["match"], request["created_ms"])
            if key != match:
                save()
                match = key
                stage_ground = ground(request["stage"])
                rules = Rules(stage_ground, args.seed + request["match"])
                log = {"t": [], "keys": [], "me": [], "opponent": []}
                print(f"match {request['match']} on {request['stage']}: ground x {stage_ground[0]:.0f}..{stage_ground[1]:.0f}, "
                      f"y {stage_ground[2]:.0f}", flush=True)
            if request["kind"] == 2:
                send("release")
                last_keys = None
                continue
            keys = rules.step(request)
            if keys != last_keys:
                send("keys " + ",".join(sorted(keys)))
                last_keys = keys
            mi = 1 - request["index"]
            log["t"].append(request["t"])
            log["keys"].append(",".join(sorted(keys)))
            log["me"].append(request["entities"][mi][2:8])
            log["opponent"].append(request["entities"][request["index"]][2:8])
    finally:
        save()
        try:
            send("quit")
        except (BrokenPipeError, SystemExit):
            pass


if __name__ == "__main__":
    main()
