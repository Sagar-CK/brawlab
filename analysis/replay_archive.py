"""Rebuild the report's per-game tables from the private, completed replay archives."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from analysis.arena_eval_utils import BOT_LEVEL_NAMES, OUTCOME_POINTS
from analysis.replay_demonstrations import compressed_csv
from brawl_lab.replay_metrics import fight_metrics

PARENT = "w256-h32-entity-s101-4h"
VARIANTS = (
    "history-32-20261124", "entity-32-20261124", "loose-weapons-32-20261125",
    "opponent-buttons-32-20261125", "imitation-6h-20261125", "imitation-8h-20261125",
    "success-weighted-20261126",
)
PPO_DEV = (32, 128, 256, 512, 1024, 2048, 3072, 4096)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/results/replay-metrics"
MEASURES = ("win", "clean_win", "close_game", "damage_dealt", "damage_taken", "net_damage",
            "stock_margin", "seconds", "decision_median_ms", "decision_p95_ms")


def batches(runs, study, pattern, expected):
    count = 0
    for path in sorted((runs / study).glob(pattern)):
        batch = json.loads(path.read_bytes())
        for game in batch["matches"]:
            if not game["complete"] or not game["benchmark_valid"]:
                raise ValueError(f"Unaccepted record in {path}: {game['file']}")
            yield path.relative_to(runs), batch["arm"], game
            count += 1
    if count != expected:
        raise ValueError(f"{study}/{pattern}: expected {expected} accepted games, found {count}")


def record(path, game, suite, policy, phase="evaluation", round_number=None, opponent=None):
    outcome = game["outcome"]
    points = OUTCOME_POINTS[outcome]
    if game.get("match_points", points) != points:
        raise ValueError(f"Outcome disagrees with points: {game['file']}")
    dealt, taken = game["damage_dealt"], game["damage_taken"]
    kos, deaths = game["stocks_taken"], game["stocks_lost"]
    median, p95 = game.get("policy_ms_median"), game.get("policy_ms_p95")
    for value in (dealt, taken, kos, deaths, game["seconds"], median, p95):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid recorded measurement in {game['file']}")
    bank_use = None
    if suite == "700-game bank":
        bank_use = "reopened" if policy == "ppo4096" else "original held-out"
    games_before_update = None if round_number is None else 8 * (round_number - 1)
    return dict(phase=phase, suite=suite, bank_use=bank_use, policy=policy, round=round_number,
                games_before_update=games_before_update, setup_id=game.get("setup_id"),
                slot=game.get("policy_slot"), seed=game.get("seed"), stage=game["stage"],
                opponent=opponent or BOT_LEVEL_NAMES[game["level"]], outcome=outcome,
                win=int(outcome == "win"), match_points=points, stocks_taken=kos, stocks_lost=deaths,
                damage_dealt=dealt, damage_taken=taken, **fight_metrics(outcome, kos, deaths, dealt, taken),
                seconds=game["seconds"], decision_median_ms=median, decision_p95_ms=p95,
                recording=game["file"], source=str(path), stop_reason=game.get("reason"),
                applied_match=game.get("applied_match"))


def study_games(runs):
    path = Path("size-pilot-20261115/comparison/validated-games.json")
    pilot = json.loads((runs / path).read_bytes())
    if len(pilot) != 2800 or not all(g["complete"] and g["benchmark_valid"] for g in pilot):
        raise ValueError("Incomplete width pilot")
    for game in pilot:
        yield record(path, game, "width pilot", game["arm"])
    for path, arm, game in batches(runs, "size-confirmation-v2-20261117", "sandbox-50-fresh/*/result.json", 1050):
        yield record(path, game, "width confirmation", arm)
    for study in VARIANTS:
        for path, arm, game in batches(runs, study, "diagnostics/*/result.json", 70):
            yield record(path, game, "development", arm)

    ppo = "ppo-bots-20261128"
    for path, arm, game in batches(runs, ppo, "train-*/diagnostics/*/result.json", 4096):
        n = int(path.parts[1].split("-")[1])
        if arm != f"ppo-train-{n-1}":
            raise ValueError(f"Unexpected rollout policy in {path}: {arm}")
        yield record(path, game, "bot training", "PPO", "training", n)
    for n in PPO_DEV:
        if n <= 2048:
            study = ppo
            prefix = "eval" if n == 32 else f"eval{n}"
            pattern = f"{prefix}-*/diagnostics/*/result.json"
        else:
            study, pattern = f"ppo{n}-dev-20261204", "*/final-*/diagnostics/rolling/result.json"
        for path, _, game in batches(runs, study, pattern, 70):
            yield record(path, game, "development", f"ppo{n}")
    for path, arm, game in batches(runs, "chosen-followup-20261201", "*/final-*/diagnostics/rolling/result.json", 200):
        yield record(path, game, "fresh Chosen", arm)
    for study, expected in (("final-test-20261130", 1400), ("ppo4096-bank-followup-20261202", 700)):
        for path, arm, game in batches(runs, study, "block-*/*/final-*/diagnostics/rolling/result.json", expected):
            yield record(path, game, "700-game bank", PARENT if arm == "imitation" else arm)

    for endpoint, study, opponent in [(256, "selfplay-256-20261203", "ppo4096"),
                                      (512, "selfplay-512-20261204", "selfplay256")]:
        for path, _, game in batches(runs, study, "train-*/batch-*/diagnostics/rolling/result.json", 256):
            n = int(path.parts[1].split("-")[1])
            yield record(path, game, "frozen opponent training", "selfplay", "training", n, opponent)
        base = "selfplay-transfer-20261204" if endpoint == 256 else study
        for path, _, game in batches(runs, base, "**/games/final-*/diagnostics/rolling/result.json",
                                     250 if endpoint == 256 else 210):
            task = path.parts[1] if endpoint == 256 else path.parts[2]
            kind = task.split("-")[0]
            suite = {"development": "development", "duel": f"fresh duel {endpoint}",
                     "dummy": "platform Dummy", "chosen": "transfer Chosen"}[kind]
            policy = "ppo4096" if task.endswith("-ppo4096") else f"selfplay{endpoint}"
            yield record(path, game, suite, policy, opponent=opponent if kind == "duel" else None)


def validate(rows, dev):
    def fixture(r):
        return r["setup_id"], r["slot"], r["seed"], r["stage"]
    expected_dev = {(r["setup_id"], r["policy_slot"], r["seed"], r["stage"]) for r in dev}
    groups = defaultdict(list)
    for r in rows:
        groups[r["suite"], r["policy"]].append(r)
    if len({r["recording"] for r in rows}) != len(rows) or len(expected_dev) != 70:
        raise ValueError("Duplicate replay or unexpected development schedule")
    for (suite, policy), games in groups.items():
        fixtures = set(map(fixture, games))
        if len(fixtures) != len(games) or len({(r["setup_id"], r["slot"]) for r in games}) != len(games):
            raise ValueError(f"Duplicate fixture in {suite}/{policy}")
        if suite == "development" and fixtures != expected_dev:
            raise ValueError(f"Wrong development fixtures for {policy}")
    for suite, expected in (("width pilot", [700]*4), ("width confirmation", [350]*3)):
        if sorted(len(g) for (s, _), g in groups.items() if s == suite) != expected:
            raise ValueError(f"Incomplete arms in {suite}")
    for suite, policies, size in (
        ("700-game bank", (PARENT, "ppo2048", "ppo4096"), 700),
        ("fresh Chosen", ("ppo2048", "ppo4096"), 100),
        ("platform Dummy", ("ppo4096", "selfplay256", "selfplay512"), 20),
        ("transfer Chosen", ("ppo4096", "selfplay256", "selfplay512"), 20),
    ):
        fx = [set(map(fixture, groups[suite, p])) for p in policies]
        if len(fx[0]) != size or any(f != fx[0] for f in fx[1:]):
            raise ValueError(f"Unmatched {suite} fixtures")
    for suite, policy, rounds in [("bot training", "PPO", 512), ("frozen opponent training", "selfplay", 64)]:
        if Counter(r["round"] for r in groups[suite, policy]) != {r: 8 for r in range(1, rounds+1)}:
            raise ValueError(f"Incomplete rollout history for {policy}")
    for endpoint in (256, 512):
        games = groups[f"fresh duel {endpoint}", f"selfplay{endpoint}"]
        slots = defaultdict(set)
        for r in games:
            slots[r["setup_id"]].add(r["slot"])
        if len(slots) != 50 or any(s != {0, 1} for s in slots.values()):
            raise ValueError(f"Unpaired fresh duel at {endpoint}")
    return expected_dev


def historical(runs, seen):
    """Earlier evaluators had different play and acceptance rules; retain their provenance."""
    rows, exclusions = [], Counter()
    for folder, phase in (("arena", "historical evaluation"), ("rl", "historical PPO rollout"),
                          ("dagger", "historical data collection")):
        for path in sorted((runs / folder).rglob("report.json")):
            source = path.relative_to(runs)
            report = json.loads(path.read_bytes())
            for game in report.get("matches", []):
                if not isinstance(game, dict) or "file" not in game:
                    continue
                name = game["file"]
                if not game.get("complete") or game.get("outcome") not in OUTCOME_POINTS:
                    exclusions[folder, "incomplete or unverified completion"] += 1
                    continue
                if name in seen:
                    exclusions[folder, "recording already catalogued"] += 1
                    continue
                seen.add(name)
                rows.append(record(source, game, str(source.parent.relative_to(folder)),
                                   "Chosen reference" if report.get("reference") else str(report.get("checkpoint") or "unknown").split("/runs/")[-1].removeprefix("runs/"),
                                   phase))
    return rows, exclusions


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(group):
    stats = dict(games=len(group), wins=sum(r["win"] for r in group),
                 draws=sum(r["outcome"] == "draw" for r in group),
                 losses=sum(r["outcome"] == "loss" for r in group),
                 points=sum(r["match_points"] for r in group))
    for key in MEASURES:
        observed = [r[key] for r in group if r[key] is not None]
        stats[key] = round(fmean(observed), 6) if observed else None
        if key.startswith("decision_"):
            stats[key + "_n"] = len(observed)
    return stats


def summary_tables(rows, dev):
    groups = defaultdict(list)
    for r in rows:
        suites = [r["suite"]]
        if r["suite"] == "width confirmation" and (r["setup_id"], r["slot"], r["seed"], r["stage"]) in dev:
            suites.append("development")
        for suite in suites:
            for dim in ("all", "stage", "opponent"):
                value = "All" if dim == "all" else r[dim]
                groups[r["phase"], suite, r["policy"], dim, value].append(r)
            if r["round"] is not None:
                groups[r["phase"], suite, r["policy"], "round", str(r["round"])].append(r)
    return [dict(phase=k[0], suite=k[1], policy=k[2], group_by=k[3], group=k[4], **summarize(g))
            for k, g in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    runs = args.archive_root / "runs"
    dev = json.loads((ROOT / "experiments/history-32-20261124/schedule.json").read_bytes())
    rows = list(study_games(runs))
    fixtures = validate(rows, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    compressed_csv(args.out / "games.csv.gz", rows)
    summaries = summary_tables(rows, fixtures)
    write_csv(args.out / "summary.csv", summaries)
    old, exclusions = historical(runs, {r["recording"] for r in rows})
    compressed_csv(args.out / "historical-games.csv.gz", old)
    write_csv(args.out / "historical-summary.csv", summary_tables(old, set()))
    write_csv(args.out / "historical-exclusions.csv", [dict(archive=a, reason=b, records=n)
                                                       for (a,b),n in sorted(exclusions.items())])
    print(f"{len(rows):,} study games and {len(old):,} distinct earlier games")


if __name__ == "__main__":
    main()
