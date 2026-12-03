"""Summarize a directory of converted matches: hours, matches, legends, stages, bot levels, outcomes.

Usage: python -m brawl_lab.state_stats data/state/collector [--out stats.json]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

LEVELS = {1: "Dummy", 3: "Weak", 4: "Easy", 5: "Medium", 6: "Hard", 7: "Extreme", 8: "Chosen", 10: "Dummy"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    legends, stages, levels, wins = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    ticks = matches = 0
    lengths = []
    for path in args.directory.rglob("*.npz"):
        with np.load(path, allow_pickle=False) as z:
            report = json.loads(str(z["report"]))
        matches += 1
        ticks += report.get("ticks", 0)
        lengths.append(report.get("ticks", 0) * 16 / 1000)
        stages[report.get("stage")] += 1
        difficulty = report.get("difficulty", {})
        for entity, name in report.get("entities", {}).items():
            legends[name] += 1
            level = LEVELS.get(difficulty.get(entity), str(difficulty.get(entity)))
            levels[level] += 1
            if int(entity) in (report.get("winners") or []):
                wins[level] += 1
    summary = {
        "matches": matches, "hours": round(ticks * 16 / 3.6e6, 1), "player_ticks": 2 * ticks,
        "match_seconds": {"median": round(float(np.median(lengths)), 1), "p10": round(float(np.percentile(lengths, 10)), 1),
                          "p90": round(float(np.percentile(lengths, 90)), 1)} if lengths else {},
        "legends": len(legends), "stages": dict(stages.most_common()),
        "bot_levels": dict(levels.most_common()),
        "win_rate_by_level": {k: round(wins[k] / v, 3) for k, v in levels.items()},
        "top_legends": dict(legends.most_common(10)),
    }
    text = json.dumps(summary, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
