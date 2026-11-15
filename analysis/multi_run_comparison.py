r"""Win rates and model gaps combined over several training runs, with 95% ranges.

Training the same model twice gives two different policies, and they can score quite
differently. Each model here has several training runs (for example 3 seeds), and
every run is evaluated on the same schedule of matches.

The combined number is the plain average over runs. The 95% range covers two kinds
of luck, using a two-level bootstrap, repeated many times:
    1. match luck: draw the schedule's matches with replacement (the same draw for
       every run and model, so comparisons stay paired by match);
    2. training luck: draw each model's training runs with replacement.
The middle 95% of the resampled results is the range. A model whose runs disagree
gets a wider range than one whose runs agree, even when both average the same.

With a single run per model, only match luck is covered, as in paired_model_gaps.py;
the script says so.

Usage:
    uv run python analysis/multi_run_comparison.py \\
        att05=runs/arena/att05-seed1 att05=runs/arena/att05-seed2 \\
        sft2-att05=runs/arena/sft2-att05-seed1 sft2-att05=runs/arena/sft2-att05-seed2 \\
        [--all-pairs] [--out runs.json]

Repeat a model's name once per training run. Within one run, a comma-separated list
of folders pools several evaluation schedules, as in the other scripts. The first
model is the baseline; --all-pairs compares every pair instead.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

# arena_eval_utils.py sits next to this file; running the script puts this folder
# on sys.path.
from arena_eval_utils import (
    ALL_LEVELS_LABEL,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    BOT_LEVEL_NAMES,
    PER_MATCH_METRICS,
    ModelMatches,
    PairGapsByLevel,
    add_all_pairs_argument,
    add_models_argument,
    add_out_argument,
    baseline_model_pairs,
    bot_level_groups,
    gap_table_lines,
    load_arena_matches,
    save_json,
)

# One model's training runs, each with its complete matches.
ModelRuns = list[ModelMatches]
# A (schedule seed, bot level) key that identifies one match of the schedule.
MatchKey = tuple[int, int]
# Per-run and combined win rates of one model at one group of bot levels.
CombinedWinRate = dict[str, Any]

# Width of one training run's column in the printed win-rate table.
RUN_COLUMN_WIDTH = 8


def group_runs_by_model(
    model_arguments: list[tuple[str, str]],
) -> dict[str, list[str]]:
    """Group NAME=DIR arguments by model name: each repeat of a name is one run.

    Args:
        model_arguments: (model name, folders) tuples, as
            arena_eval_utils.parse_model_argument returns them.

    Returns:
        Model name -> the folders of each of its training runs, in the order given.
        Models keep the order in which their names first appear.
    """
    folders_by_model: dict[str, list[str]] = {}
    for model, folders in model_arguments:
        folders_by_model.setdefault(model, []).append(folders)
    return folders_by_model


def load_runs_by_model(
    folders_by_model: dict[str, list[str]],
) -> dict[str, ModelRuns]:
    """Load the matches of every training run of every model.

    Args:
        folders_by_model: The output of group_runs_by_model.

    Returns:
        Model name -> one ModelMatches per training run.
    """
    return {
        model: [load_arena_matches(folders) for folders in run_folders]
        for model, run_folders in folders_by_model.items()
    }


def shared_match_keys(runs: ModelRuns, levels: list[int]) -> list[MatchKey]:
    """Find the matches that every given run played, at some bot levels.

    Args:
        runs: Training runs, possibly of several models.
        levels: Bot levels to include.

    Returns:
        The shared (schedule seed, bot level) keys, sorted so bootstrap draws are
        reproducible.
    """
    keys = set.intersection(*(set(run) for run in runs)) if runs else set()
    return sorted(key for key in keys if key[1] in levels)


def metric_matrix(runs: ModelRuns, keys: list[MatchKey], metric: str) -> np.ndarray:
    """Tabulate one metric for every run and match.

    Args:
        runs: One model's training runs.
        keys: The matches to include, all played by every run.
        metric: A key of arena_eval_utils.PER_MATCH_METRICS.

    Returns:
        An array of shape (runs, matches) with the metric's per-match values.
    """
    per_match_value = PER_MATCH_METRICS[metric]
    return np.array([[per_match_value(run[key]) for key in keys] for run in runs])


def draw_bootstrap_indices(
    rng: np.random.Generator, matches: int, runs_per_model: list[int], samples: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Draw the resampled matches and runs for every bootstrap sample.

    Args:
        rng: Random generator.
        matches: Number of shared matches.
        runs_per_model: Number of training runs of each model in the comparison.
        samples: Number of bootstrap samples.

    Returns:
        (match indices of shape (samples, matches), one array of run indices of
        shape (samples, runs) per model). The match draw is shared by all models.
    """
    match_indices = rng.integers(0, matches, size=(samples, matches))
    run_indices = [
        rng.integers(0, runs, size=(samples, runs)) for runs in runs_per_model
    ]
    return match_indices, run_indices


def resampled_means(
    values: np.ndarray, match_indices: np.ndarray, run_indices: np.ndarray
) -> np.ndarray:
    """Average a (runs, matches) table over resampled matches, then resampled runs.

    Args:
        values: One model's metric values, shape (runs, matches).
        match_indices: Resampled match indices, shape (samples, matches).
        run_indices: Resampled run indices, shape (samples, runs).

    Returns:
        One mean per bootstrap sample, shape (samples,).
    """
    # Each run's mean over the resampled matches: shape (runs, samples).
    run_means = values[:, match_indices].mean(axis=2)
    # For sample b, pick the runs drawn for b: shape (samples, runs).
    samples = np.arange(match_indices.shape[0])[:, None]
    picked_run_means = run_means[run_indices, samples]
    return picked_run_means.mean(axis=1)


def percentile_range(resampled: np.ndarray) -> tuple[float, float]:
    """Take the middle 95% of bootstrap results.

    Args:
        resampled: One result per bootstrap sample.

    Returns:
        The (2.5th, 97.5th) percentiles.
    """
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(low), float(high)


def combined_win_rate(
    runs: ModelRuns,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> CombinedWinRate | None:
    """Combine one model's win rate over its training runs, with a 95% range.

    Args:
        runs: The model's training runs.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "runs", "matches" (shared by all runs), "per_run" (each run's win
        rate), "win_rate" (their average), "low" and "high". None when the runs share
        fewer than 2 matches.
    """
    keys = shared_match_keys(runs, levels)
    if len(keys) < 2:
        return None

    wins = metric_matrix(runs, keys, "win_rate")
    rng = np.random.default_rng(seed)
    match_indices, (run_indices,) = draw_bootstrap_indices(
        rng, len(keys), [len(runs)], samples
    )
    low, high = percentile_range(resampled_means(wins, match_indices, run_indices))
    return {
        "runs": len(runs),
        "matches": len(keys),
        "per_run": wins.mean(axis=1).tolist(),
        "win_rate": float(wins.mean()),
        "low": low,
        "high": high,
    }


def gaps_across_runs(
    baseline_runs: ModelRuns,
    model_runs: ModelRuns,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any] | None:
    """Compare a model to a baseline over all their training runs.

    Args:
        baseline_runs: The baseline model's training runs.
        model_runs: The compared model's training runs.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "matches" (shared by every run of both models), "baseline_runs",
        "model_runs", and one entry per metric in PER_MATCH_METRICS holding "gap"
        (model average minus baseline average), "low", "high" and "significant".
        None when fewer than 2 matches are shared.
    """
    keys = shared_match_keys(baseline_runs + model_runs, levels)
    if len(keys) < 2:
        return None

    rng = np.random.default_rng(seed)
    # One draw for all metrics, so each metric sees the same resampled experiments.
    match_indices, (baseline_run_indices, model_run_indices) = draw_bootstrap_indices(
        rng, len(keys), [len(baseline_runs), len(model_runs)], samples
    )

    gaps: dict[str, Any] = {
        "matches": len(keys),
        "baseline_runs": len(baseline_runs),
        "model_runs": len(model_runs),
    }
    for metric in PER_MATCH_METRICS:
        baseline_values = metric_matrix(baseline_runs, keys, metric)
        model_values = metric_matrix(model_runs, keys, metric)
        resampled_gaps = resampled_means(
            model_values, match_indices, model_run_indices
        ) - resampled_means(baseline_values, match_indices, baseline_run_indices)
        low, high = percentile_range(resampled_gaps)
        gaps[metric] = {
            "gap": float(model_values.mean() - baseline_values.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
        }
    return gaps


def combined_win_rates_by_level(
    runs_by_model: dict[str, ModelRuns],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, dict[str, CombinedWinRate | None]]:
    """Combine every model's win rate over its runs, per group of bot levels.

    Args:
        runs_by_model: Each model's training runs, keyed by model name.
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        Model name -> level group label -> the output of combined_win_rate.
    """
    groups = bot_level_groups(level_names)
    return {
        model: {
            label: combined_win_rate(runs, levels, samples) for label, levels in groups
        }
        for model, runs in runs_by_model.items()
    }


def gaps_across_runs_by_level(
    runs_by_model: dict[str, ModelRuns],
    pairs: list[tuple[str, str]],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> list[PairGapsByLevel]:
    """Compare every chosen pair of models over their runs, per group of bot levels.

    Args:
        runs_by_model: Each model's training runs, keyed by model name.
        pairs: (baseline, model) pairs, from arena_eval_utils.baseline_model_pairs.
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        One dict per pair with "baseline", "model" and "levels": level group label ->
        the output of gaps_across_runs. This is the layout
        arena_eval_utils.gap_table_lines prints.
    """
    groups = bot_level_groups(level_names)
    return [
        {
            "baseline": baseline,
            "model": model,
            "levels": {
                label: gaps_across_runs(
                    runs_by_model[baseline], runs_by_model[model], levels, samples
                )
                for label, levels in groups
            },
        }
        for baseline, model in pairs
    ]


def combined_win_rate_table_lines(
    win_rates: dict[str, dict[str, CombinedWinRate | None]],
    label: str = ALL_LEVELS_LABEL,
) -> list[str]:
    """Build the printed table of per-run and combined win rates for one level group.

    Args:
        win_rates: The output of combined_win_rates_by_level.
        label: The level group to show, for example "All levels" or "Hard".

    Returns:
        The table's lines: a header, then one line per model.
    """
    # Results for this level group, skipping models with too few shared matches.
    results = [
        result for levels in win_rates.values() if (result := levels[label]) is not None
    ]
    most_runs = max((len(result["per_run"]) for result in results), default=0)
    name_width = max((len(model) for model in win_rates), default=0) + 2

    run_headers = "".join(
        f"{f'Run {i}':>{RUN_COLUMN_WIDTH}}" for i in range(1, most_runs + 1)
    )
    lines = [f"{'':<{name_width}}{run_headers}   Combined [95% range] (matches)"]
    for model, levels in win_rates.items():
        result = levels[label]
        if result is None:
            lines.append(f"{model:<{name_width}}  too few shared matches")
            continue
        per_run = "".join(
            f"{rate:>{RUN_COLUMN_WIDTH}.0%}" for rate in result["per_run"]
        )
        # Models with fewer runs get blank cells, so the Combined column lines up.
        padding = " " * RUN_COLUMN_WIDTH * (most_runs - len(result["per_run"]))
        combined = (
            f"{result['win_rate']:.0%} [{result['low'] * 100:.0f}-{result['high']:.0%}]"
            f" ({result['matches']})"
        )
        lines.append(f"{model:<{name_width}}{per_run}{padding}   {combined}")
    return lines


def main() -> None:
    """Parse the command line, print both tables and optionally save them."""
    parser = argparse.ArgumentParser(
        description="Win rates and gaps combined over several training runs."
    )
    add_models_argument(
        parser,
        "a model's name and one training run's arena folder(s); repeat the name "
        "once per run; the first model is the baseline",
    )
    add_all_pairs_argument(parser)
    add_out_argument(parser)
    args = parser.parse_args()

    runs_by_model = load_runs_by_model(group_runs_by_model(args.models))
    single_run_models = [m for m, runs in runs_by_model.items() if len(runs) == 1]

    win_rates = combined_win_rates_by_level(runs_by_model)
    print(f"Win rate per training run, {ALL_LEVELS_LABEL.lower()}")
    print("\n".join(combined_win_rate_table_lines(win_rates)))

    all_pair_gaps: list[PairGapsByLevel] = []
    if len(runs_by_model) > 1:
        pairs = baseline_model_pairs(list(runs_by_model), args.all_pairs)
        all_pair_gaps = gaps_across_runs_by_level(runs_by_model, pairs)
        print(
            f"\nGap across training runs, {ALL_LEVELS_LABEL.lower()}: gap [95% range]"
        )
        print("\n".join(gap_table_lines(all_pair_gaps)))
        print("* = real difference (range does not include 0)")

    if single_run_models:
        print(
            "\nNote: only one training run for "
            + ", ".join(single_run_models)
            + "; their ranges cover match luck only, not training luck."
        )

    if args.out:
        save_json(
            {
                "confidence": 0.95,
                "interval": f"two-level bootstrap, {BOOTSTRAP_SAMPLES} samples",
                "models": win_rates,
                "comparisons": all_pair_gaps,
            },
            args.out,
        )
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
