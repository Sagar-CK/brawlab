"""Explicit adapter and setup verification for the November development bank.

The final bank is deliberately outside this local functionality check. A capped
match is scored by stocks; equal stocks are a draw, worth half a match point.
"""
from __future__ import annotations

import re


def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def termination_errors(header):
    """Require an elimination or a fully observed frozen simulation deadline."""
    entry = header.get("config", {}).get("entry") or {}
    result = header.get("result") or {}
    ticks = header.get("ticks") or {}
    limit = entry.get("match_limit_ms")
    elapsed = ticks.get("last_t", -1) - result.get("match_start", 0)
    eliminated = any(f.get("life_state") == 7 for f in result.get("final", []))
    if result.get("reason") == "max_match_sim_ms":
        if not entry.get("benchmark") or limit != 480000 or not 480000 <= elapsed <= 480016:
            return [f"invalid deadline: observed {elapsed} ms, expected 480000..480016"]
    elif not eliminated:
        # A normal game-over can also be a stock tie at the game's time limit.
        if result.get("reason") != "game_over" or limit != 480000 or not 480000 <= elapsed <= 480512:
            return [f"no elimination or verified deadline: {result.get('reason')}, {elapsed} ms"]
    elif result.get("end_time", 0) - result.get("match_start", 0) > 480016:
        return ["elimination occurred after frozen deadline"]
    return []


def development_schedule(bank, setup_ids):
    if bank["game_build"] != "b4352ef2a1c9" or bank["cadence_ms"] != 16:
        raise ValueError("unsupported game build or cadence")
    if (bank["lives"], bank["match_limit_ms"], bank["action_mode"], bank["temperature"], bank["draw_score"]) != (3, 480000, "sample", 1., .5):
        raise ValueError("unsupported benchmark settings")
    if not setup_ids or any(not s.startswith("development-") for s in setup_ids):
        raise ValueError("only explicit development setups may be opened")
    entries = []
    for row in bank["setups"]:
        if row["setup_id"] not in setup_ids:
            continue
        slot = row["policy_slot"]
        if slot not in (0, 1) or len(row["legends"]) != 2:
            raise ValueError("invalid fighter slots")
        difficulty = [row["opponent_level"]] * 2
        difficulty[slot] = 8
        entries.append({**row, "difficulty": difficulty, "benchmark": "development-size-pilot-20261115",
                        "match_limit_ms": bank["match_limit_ms"]})
    if {(e["setup_id"], e["policy_slot"]) for e in entries} != {(s, v) for s in setup_ids for v in (0, 1)}:
        raise ValueError("each setup needs exactly both slots")
    if len(entries) != 2 * len(setup_ids):
        raise ValueError("duplicate setups")
    return entries


def validate_header(header):
    """Return concrete mismatches; invalid runs cannot enter benchmark summaries."""
    cfg = header["config"]
    e = cfg["entry"]
    errors = []
    def check(name, actual, expected):
        if actual != expected:
            errors.append(f"{name}: {actual!r} != {expected!r}")
    check("build", str(header["version"]).split("/")[-1], "b4352ef2a1c9")
    check("requested seed", cfg.get("forced_seed"), e["seed"])
    # Build-locked LevelType internal name (display names need not equal map IDs).
    check("stage", header["level"].get("_-02r"), e["stage"])
    entities = {x["id"]: x for x in header["entities"]}
    ordered = [entities[i] for i in header["entity_ids"]]
    check("legends", [norm(x["hero"]["mDisplayName"]) for x in ordered], [norm(x) for x in e["legends"]])
    check("difficulty", [x["bot_difficulty"] for x in ordered], e["difficulty"])
    check("lives", header["lives_setting"], 3)
    check("duration", header["layout"].get("mode_duration_s"), e["match_limit_ms"] / 1000)
    check("gaps", header["ticks"]["gaps"], 0)
    if header.get("policy"):
        check("policy slot", header["policy"]["entity_index"], e["policy_slot"])
    return errors
