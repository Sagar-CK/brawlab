"""Shared helpers for the arena evaluation scripts in analysis/.

Used by win_rate_ranges.py, paired_model_gaps.py, damage_vs_points.py,
multi_run_comparison.py, game_rates.py and play_style.py:
    - loading games from published per-game CSVs or arena report.json files,
    - the bot levels evaluated and how they are grouped in tables,
    - the per-game metrics compared between models, and the printed gap table,
    - the setup bootstrap behind every 95% range,
    - which (baseline, model) pairs to compare,
    - the NAME=SOURCE[,SOURCE...] model arguments, --all-pairs and --out options,
    - saving results as JSON.

A setup fixes the stage, fighters, bot level and game seed. Every setup is played
from both fighter slots, so its two games are not independent: they are always
resampled together. This module has no command line of its own.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# One game's result (keys such as "level", "outcome").
ArenaMatch = dict[str, Any]
# All games of one model, keyed by (setup ID, policy slot).
ModelMatches = dict[tuple[str, int], ArenaMatch]
# Bot level -> sorted IDs of the setups played at that level.
SetupsByLevel = dict[int, list[str]]
# Gap, range ends and significance of one metric between two models.
MetricGap = dict[str, Any]
# A (baseline, model) pair with its gaps (a MetricGap per metric) per bot level group.
PairGapsByLevel = dict[str, Any]

# Bot levels of the 700-game bank, with their display names.
BOT_LEVEL_NAMES: dict[int, str] = {
    1: "Dummy",
    3: "Weak",
    4: "Easy",
    5: "Medium",
    6: "Hard",
    7: "Extreme",
    8: "Chosen",
}

# Both fighter slots; every setup must be played from each.
POLICY_SLOTS = (0, 1)

# Games are stopped at this length (recorded as 480.016 seconds).
TIME_CAP_SECONDS = 480

# Columns that may hold a game's median time per policy decision, in milliseconds.
DECISION_MS_COLUMNS = ("policy_ms_median", "median_decision_ms")

# Match points per outcome.
OUTCOME_POINTS: dict[str, float] = {"win": 1.0, "draw": 0.5, "loss": 0.0}

# Columns that can tell several policies apart within one CSV.
ARM_COLUMNS = ("arm", "training_games", "games")

# Label of the group that pools all bot levels.
ALL_LEVELS_LABEL = "All levels"

# Width of one metric's column in the printed gap table.
GAP_COLUMN_WIDTH = 28

# Adjusted p-values below this are marked significant.
SIGNIFICANCE_LEVEL = 0.05

# Resamples for the bootstrap ranges, as in the README's intervals.
BOOTSTRAP_SAMPLES = 50_000

# Fixed random seed, so the same reports always give the same ranges.
BOOTSTRAP_SEED = 0

# Per-game value of each compared metric, computed from one game's result.
PER_MATCH_METRICS: dict[str, Callable[[ArenaMatch], float]] = {
    "match_points": lambda match: OUTCOME_POINTS[match["outcome"]],
    "net_damage": lambda match: match["damage_dealt"] - match["damage_taken"],
    "stock_margin": lambda match: match["stocks_taken"] - match["stocks_lost"],
}

# Column titles of the printed gap table.
METRIC_COLUMN_TITLES: dict[str, str] = {
    "match_points": "Points (total)",
    "net_damage": "Net damage/game",
    "stock_margin": "Stock margin/game",
}

# Decimal places of each metric in the printed gap table.
METRIC_DECIMALS: dict[str, int] = {
    "match_points": 1,
    "net_damage": 1,
    "stock_margin": 2,
}


def read_source_rows(source: str) -> list[dict[str, Any]]:
    """Read the raw rows of one results source.

    Args:
        source: A per-game CSV, optionally followed by "@ARM" to keep only one policy
            (matched against the "arm" or "training_games" column), or an arena
            folder containing a report.json written by brawl_lab.state_arena.

    Returns:
        The rows, not yet checked. Crashed or incomplete report.json matches are
        left out, so their setups fail the both-slots check when loaded.

    Raises:
        ValueError: If "@ARM" is given but matches no rows or no arm column exists.
    """
    path, _, arm = source.partition("@")
    if Path(path).is_dir():
        if arm:
            raise ValueError(f"{source}: @ARM only applies to CSV files")
        report = json.loads((Path(path) / "report.json").read_text())
        return [
            match
            for match in report["matches"]
            if "error" not in match and match.get("complete")
        ]

    with Path(path).open(newline="") as stream:
        rows: list[dict[str, Any]] = list(csv.DictReader(stream))
    if not arm:
        return rows
    column = next((c for c in ARM_COLUMNS if rows and c in rows[0]), None)
    if column is None:
        raise ValueError(f"{source}: no {' or '.join(ARM_COLUMNS)} column")
    selected = [row for row in rows if row[column] == arm]
    if not selected:
        raise ValueError(f"{source}: no rows with {column} {arm!r}")
    return selected


def parse_match(row: dict[str, Any], source: str) -> ArenaMatch:
    """Convert one raw row to a game result with typed values.

    Args:
        row: A CSV row or a report.json match.
        source: Where the row came from, for error messages.

    Returns:
        The game's setup, slot, seed (None if not recorded), outcome, stocks,
        damage, length and median decision time in ms (None if not recorded).

    Raises:
        ValueError: If a field is missing or malformed, or a recorded match_points
            disagrees with the outcome.
    """
    try:
        match: ArenaMatch = {
            "setup_id": str(row["setup_id"]),
            "policy_slot": int(row["policy_slot"]),
            # Some published CSVs leave out the game seed; then it is None.
            "seed": int(row["seed"]) if row.get("seed") not in (None, "") else None,
            "level": int(row["level"]),
            "outcome": row["outcome"],
            "stocks_taken": int(row["stocks_taken"]),
            "stocks_lost": int(row["stocks_lost"]),
            "damage_dealt": float(row["damage_dealt"]),
            "damage_taken": float(row["damage_taken"]),
            "seconds": float(row["seconds"]),
            "decision_ms": next(
                (
                    float(row[column])
                    for column in DECISION_MS_COLUMNS
                    if row.get(column) not in (None, "")
                ),
                None,
            ),
        }
        points = OUTCOME_POINTS[match["outcome"]]
    except KeyError as error:
        raise ValueError(f"{source}: missing or unknown value {error}") from error
    if "match_points" in row and float(row["match_points"]) != points:
        raise ValueError(
            f"{source}: match_points {row['match_points']} does not fit outcome "
            f"{match['outcome']!r} in {match['setup_id']}"
        )
    return match


def load_arena_matches(sources: str) -> ModelMatches:
    """Load all games of one model from one or more sources.

    Args:
        sources: One source, or several separated by commas; see read_source_rows.

    Returns:
        The model's games keyed by (setup ID, policy slot).

    Raises:
        ValueError: If there are no games, a game appears twice, a setup is missing a
            slot, or a setup's two games disagree on level or seed.
    """
    matches: ModelMatches = {}
    for source in sources.split(","):
        for row in read_source_rows(source):
            match = parse_match(row, source)
            key = (match["setup_id"], match["policy_slot"])
            if key in matches:
                raise ValueError(
                    f"{source}: duplicate game {key}; select one policy with @ARM?"
                )
            matches[key] = match
    if not matches:
        raise ValueError(f"{sources}: no complete games")

    slots_by_setup: dict[str, list[int]] = {}
    for setup, slot in matches:
        slots_by_setup.setdefault(setup, []).append(slot)
    for setup in sorted(slots_by_setup):
        slots = sorted(slots_by_setup[setup])
        if slots != list(POLICY_SLOTS):
            raise ValueError(f"{sources}: setup {setup} has slots {slots}, need [0, 1]")
        first, second = (matches[setup, slot] for slot in POLICY_SLOTS)
        if any(first[field] != second[field] for field in ("level", "seed")):
            raise ValueError(f"{sources}: setup {setup} differs between slots")
    return matches


def load_matches_by_model(
    model_arguments: list[tuple[str, str]],
) -> dict[str, ModelMatches]:
    """Load every model's matches from parsed NAME=SOURCE[,SOURCE...] arguments.

    Args:
        model_arguments: (model name, sources) tuples, as parse_model_argument
            returns them, in display order.

    Returns:
        Each model's games, keyed by model name in the same order.

    Raises:
        ValueError: If two models have the same name.
    """
    names = [model for model, _ in model_arguments]
    if len(set(names)) != len(names):
        raise ValueError(f"model names must be unique, got {names}")
    return {model: load_arena_matches(sources) for model, sources in model_arguments}


def bot_level_groups(
    level_names: dict[int, str],
) -> list[tuple[str, list[int]]]:
    """List the groups of bot levels to report: each level alone, then all pooled.

    Args:
        level_names: Bot levels, mapping level number to its display name.

    Returns:
        (label, level numbers) pairs, for example ("Hard", [6]) and
        ("All levels", [1, 3, 4, 5, 6, 7, 8]).
    """
    groups = [(name, [level]) for level, name in level_names.items()]
    groups.append((ALL_LEVELS_LABEL, list(level_names)))
    return groups


def setups_by_level(matches: ModelMatches, levels: list[int]) -> SetupsByLevel:
    """List the setups a model played at some bot levels.

    Args:
        matches: The model's games.
        levels: Bot levels to include.

    Returns:
        Each level with at least one setup -> its sorted setup IDs.
    """
    setups: dict[int, set[str]] = {}
    for (setup, _), match in matches.items():
        if match["level"] in levels:
            setups.setdefault(match["level"], set()).add(setup)
    return {level: sorted(setups[level]) for level in sorted(setups)}


def common_setups(runs: list[ModelMatches], levels: list[int]) -> SetupsByLevel:
    """Check that all runs played the same setups, and list those setups.

    Comparing only the setups that happen to be shared could hide missing games, so
    a difference is an error.

    Args:
        runs: The games of each model or training run.
        levels: Bot levels to include.

    Returns:
        The setups per level, the same for every run.

    Raises:
        ValueError: If the runs' setups or levels differ, or their seeds differ
            where both runs recorded them.
    """
    first = setups_by_level(runs[0], levels)
    for run in runs[1:]:
        if setups_by_level(run, levels) != first:
            raise ValueError("models did not play the same setups at the same levels")
        for setups in first.values():
            for setup in setups:
                seeds = (run[setup, 0]["seed"], runs[0][setup, 0]["seed"])
                # Seeds are compared only when both models recorded them.
                if None not in seeds and seeds[0] != seeds[1]:
                    raise ValueError(f"models played setup {setup} with other seeds")
    return first


def setup_values(
    matches: ModelMatches, setups: SetupsByLevel, metric: str
) -> np.ndarray:
    """Tabulate one metric per setup, averaged over its two fighter slots.

    Args:
        matches: One model's games.
        setups: The setups per level, from common_setups.
        metric: A key of PER_MATCH_METRICS.

    Returns:
        One value per setup, ordered by level and setup ID.
    """
    value = PER_MATCH_METRICS[metric]
    return np.array(
        [
            sum(value(matches[setup, slot]) for slot in POLICY_SLOTS)
            / len(POLICY_SLOTS)
            for level_setups in setups.values()
            for setup in level_setups
        ]
    )


def draw_setup_weights(
    rng: np.random.Generator, setups: SetupsByLevel, samples: int
) -> np.ndarray:
    """Draw bootstrap resamples of setups, separately within each bot level.

    Args:
        rng: Random generator.
        setups: The setups per level.
        samples: Number of bootstrap samples.

    Returns:
        How often each setup was drawn, divided by the number of setups: shape
        (samples, setups), in the order of setup_values. Each row sums to 1, so
        `weights @ values` gives resampled means.
    """
    counts = [
        rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=samples)
        for ids in setups.values()
    ]
    total = sum(len(ids) for ids in setups.values())
    return np.hstack(counts) / total


def percentile_range(resampled: np.ndarray) -> tuple[float, float]:
    """Take the middle 95% of bootstrap results.

    Args:
        resampled: One result per bootstrap sample.

    Returns:
        The (2.5th, 97.5th) percentiles.
    """
    low, high = np.percentile(resampled, [2.5, 97.5])
    # Rounding removes floating-point noise, so that a range ending exactly at 0 is
    # not marked significant.
    return round(float(low), 9), round(float(high), 9)


def parse_model_argument(argument: str) -> tuple[str, str]:
    """Split a NAME=SOURCE[,SOURCE...] command-line argument.

    Args:
        argument: The argument, for example "ppo2048=matches.csv@ppo2048".

    Returns:
        A (model name, sources) tuple, where sources may hold several
        comma-separated sources.

    Raises:
        argparse.ArgumentTypeError: If the argument has no "=" or an empty part.
    """
    model, separator, folders = argument.partition("=")
    if not separator or not model or not folders:
        raise argparse.ArgumentTypeError(
            f"expected NAME=SOURCE[,SOURCE...], got {argument!r}"
        )
    return model, folders


def add_models_argument(parser: argparse.ArgumentParser, help_text: str) -> None:
    """Add the positional NAME=SOURCE[,SOURCE...] model arguments to a parser.

    Args:
        parser: The script's argument parser.
        help_text: What the models mean for this script, shown in --help.
    """
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_argument,
        metavar="NAME=SOURCE[,SOURCE...]",
        help=help_text,
    )


def add_out_argument(parser: argparse.ArgumentParser) -> None:
    """Add the optional --out JSON file argument to a parser.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--out",
        type=Path,
        help="also save the numbers to this JSON file",
    )


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save results as indented JSON, creating parent folders if needed.

    Args:
        payload: The results to save; must be JSON-serialisable.
        path: The JSON file to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def baseline_model_pairs(models: list[str], all_pairs: bool) -> list[tuple[str, str]]:
    """Choose which (baseline, model) pairs to compare.

    Args:
        models: Model names, in the order given on the command line.
        all_pairs: Compare every pair instead of only against the first model.

    Returns:
        (baseline, model) pairs. By default the first model is the baseline for all
        others; with all_pairs, each model is the baseline for every later one.
    """
    if all_pairs:
        return [
            (baseline, model)
            for index, baseline in enumerate(models)
            for model in models[index + 1 :]
        ]
    return [(models[0], model) for model in models[1:]]


def format_gap_cell(metric: str, metric_gap: MetricGap, games: int) -> str:
    """Format one metric's gap and range for the printed gap table.

    Args:
        metric: A key of PER_MATCH_METRICS.
        metric_gap: That metric's per-game "gap", "low", "high" and "significant",
            and "significant_holm" if adjusted for multiple comparisons.
        games: Games per model; points are shown as a total over these games.

    Returns:
        A string such as "+14.5 [+2.5, +26.5]*", ending in "**" when the gap is
        significant after adjustment, else "*" when its range excludes 0.
    """
    scale = games if metric == "match_points" else 1
    decimals = METRIC_DECIMALS[metric]
    gap, low, high = (metric_gap[key] * scale for key in ("gap", "low", "high"))
    if metric_gap.get("significant_holm"):
        significance_mark = "**"
    else:
        significance_mark = "* " if metric_gap["significant"] else "  "
    return (
        f"{gap:+.{decimals}f} [{low:+.{decimals}f}, {high:+.{decimals}f}]"
        f"{significance_mark}"
    )


def gap_table_lines(
    all_pair_gaps: list[PairGapsByLevel], label: str = ALL_LEVELS_LABEL
) -> list[str]:
    """Build the printed gap table for one group of bot levels: one row per pair.

    Args:
        all_pair_gaps: One dict per pair with "baseline", "model" and "levels"
            (level group label -> one MetricGap per metric, or None), as
            paired_model_gaps.pair_gaps_by_level and multi_run_comparison return.
        label: The level group to show, for example "All levels" or "Hard".

    Returns:
        The table's lines: a header, then one line per pair.
    """
    row_names = [f"{p['model']} vs {p['baseline']}" for p in all_pair_gaps]
    name_width = max((len(name) for name in row_names), default=0) + 2

    header = f"{'':<{name_width}}" + "".join(
        f"{title:>{GAP_COLUMN_WIDTH}}" for title in METRIC_COLUMN_TITLES.values()
    )
    lines = [header]
    for row_name, pair in zip(row_names, all_pair_gaps, strict=True):
        pair_gaps = pair["levels"][label]
        if pair_gaps is None:
            lines.append(
                f"{row_name:<{name_width}}" + f"{'no games':>{GAP_COLUMN_WIDTH}}"
            )
            continue
        cells = [
            format_gap_cell(metric, pair_gaps[metric], pair_gaps["games"])
            for metric in PER_MATCH_METRICS
        ]
        lines.append(
            f"{row_name:<{name_width}}"
            + "".join(f"{cell:>{GAP_COLUMN_WIDTH}}" for cell in cells)
        )
    return lines


def add_all_pairs_argument(parser: argparse.ArgumentParser) -> None:
    """Add the optional --all-pairs flag to a parser.

    Args:
        parser: The script's argument parser.
    """
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="compare every pair of models, not only each one against the first",
    )
