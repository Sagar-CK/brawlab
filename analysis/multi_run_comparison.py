r"""Points rates and model gaps combined over several training runs, with 95% ranges.

Training the same model twice gives two different policies, and they can score quite
differently. Each model here has several training runs (for example 3 seeds), and
every run plays the same setups from both fighter slots.

The combined number is the plain average over runs. The 95% range covers two kinds
of luck, using a two-level bootstrap, repeated many times:
    1. match luck: draw setups with replacement within each bot level, keeping both
       slots together (the same draw for every run and model, so comparisons stay
       paired by setup);
    2. training luck: draw each model's training runs with replacement.
The middle 95% of the resampled results is the range. A model whose runs disagree
gets a wider range than one whose runs agree, even when both average the same.

With a single run per model, only match luck is covered, as in paired_model_gaps.py;
the script says so.

Usage:
    uv run --no-project --with numpy python analysis/multi_run_comparison.py \
        imitation=seed1.csv@imitation imitation=seed2.csv@imitation \
        ppo=seed1.csv@ppo ppo=seed2.csv@ppo [--all-pairs] [--out runs.json]

Repeat a model's name once per training run. Within one run, a comma-separated list
of sources is pooled; sources are described in paired_model_gaps.py. The first model
is the baseline; --all-pairs compares every pair instead.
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
    SetupsByLevel,
    add_all_pairs_argument,
    add_models_argument,
    add_out_argument,
    baseline_model_pairs,
    bot_level_groups,
    common_setups,
    draw_setup_weights,
    gap_table_lines,
    load_arena_matches,
    percentile_range,
    save_json,
    setup_values,
)

# One model's training runs, each with all its games.
ModelRuns = list[ModelMatches]
# Per-run and combined points rates of one model at one group of bot levels.
CombinedPoints = dict[str, Any]

# Width of one training run's column in the printed points-rate table.
RUN_COLUMN_WIDTH = 8


def group_runs_by_model(
    model_arguments: list[tuple[str, str]],
) -> dict[str, list[str]]:
    """Group NAME=SOURCE arguments by model name: each repeat of a name is one run.

    Args:
        model_arguments: (model name, sources) tuples, as
            arena_eval_utils.parse_model_argument returns them.

    Returns:
        Model name -> the sources of each of its training runs, in the order given.
        Models keep the order in which their names first appear.
    """
    sources_by_model: dict[str, list[str]] = {}
    for model, sources in model_arguments:
        sources_by_model.setdefault(model, []).append(sources)
    return sources_by_model


def load_runs_by_model(
    sources_by_model: dict[str, list[str]],
) -> dict[str, ModelRuns]:
    """Load the games of every training run of every model.

    Args:
        sources_by_model: The output of group_runs_by_model.

    Returns:
        Model name -> one ModelMatches per training run.
    """
    return {
        model: [load_arena_matches(sources) for sources in run_sources]
        for model, run_sources in sources_by_model.items()
    }


def metric_matrix(runs: ModelRuns, setups: SetupsByLevel, metric: str) -> np.ndarray:
    """Tabulate one metric for every run and setup.

    Args:
        runs: One model's training runs.
        setups: The setups per level, played by every run.
        metric: A key of arena_eval_utils.PER_MATCH_METRICS.

    Returns:
        An array of shape (runs, setups), averaged over fighter slots.
    """
    return np.array([setup_values(run, setups, metric) for run in runs])


def draw_run_indices(
    rng: np.random.Generator, runs_per_model: list[int], samples: int
) -> list[np.ndarray]:
    """Draw the resampled training runs for every bootstrap sample.

    Args:
        rng: Random generator.
        runs_per_model: Number of training runs of each model in the comparison.
        samples: Number of bootstrap samples.

    Returns:
        One array of run indices of shape (samples, runs) per model.
    """
    return [rng.integers(0, runs, size=(samples, runs)) for runs in runs_per_model]


def resampled_means(
    values: np.ndarray, setup_weights: np.ndarray, run_indices: np.ndarray
) -> np.ndarray:
    """Average a (runs, setups) table over resampled setups, then resampled runs.

    Args:
        values: One model's metric values, shape (runs, setups).
        setup_weights: Output of arena_eval_utils.draw_setup_weights, shape
            (samples, setups).
        run_indices: Resampled run indices, shape (samples, runs).

    Returns:
        One mean per bootstrap sample, shape (samples,).
    """
    # Each run's mean over the resampled setups: shape (samples, runs).
    run_means = setup_weights @ values.T
    return np.take_along_axis(run_means, run_indices, axis=1).mean(axis=1)


def combined_points(
    runs: ModelRuns,
    levels: list[int],
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> CombinedPoints | None:
    """Combine one model's points rate over its training runs, with a 95% range.

    Args:
        runs: The model's training runs.
        levels: Bot levels to include.
        samples: Number of bootstrap samples.
        seed: Random seed, so the result is reproducible.

    Returns:
        A dict with "runs", "games" (per run), "per_run" (each run's
        points rate), "points_rate" (their average), "low" and "high". None when no run
        played these levels.
    """
    setups = common_setups(runs, levels)
    if not setups:
        return None

    points = metric_matrix(runs, setups, "match_points")
    rng = np.random.default_rng(seed)
    weights = draw_setup_weights(rng, setups, samples)
    (run_indices,) = draw_run_indices(rng, [len(runs)], samples)
    low, high = percentile_range(resampled_means(points, weights, run_indices))
    return {
        "runs": len(runs),
        "games": 2 * points.shape[1],
        "per_run": points.mean(axis=1).tolist(),
        "points_rate": float(points.mean()),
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
        A dict with "games" (per run), "baseline_runs",
        "model_runs", and one entry per metric in PER_MATCH_METRICS holding "gap"
        (model average minus baseline average), "low", "high" and "significant".
        None when no run played these levels.
    """
    setups = common_setups(baseline_runs + model_runs, levels)
    if not setups:
        return None

    rng = np.random.default_rng(seed)
    # One draw for all metrics, so each metric sees the same resampled experiments.
    weights = draw_setup_weights(rng, setups, samples)
    baseline_run_indices, model_run_indices = draw_run_indices(
        rng, [len(baseline_runs), len(model_runs)], samples
    )

    gaps: dict[str, Any] = {
        "games": 2 * weights.shape[1],
        "baseline_runs": len(baseline_runs),
        "model_runs": len(model_runs),
    }
    for metric in PER_MATCH_METRICS:
        baseline_values = metric_matrix(baseline_runs, setups, metric)
        model_values = metric_matrix(model_runs, setups, metric)
        resampled_gaps = resampled_means(
            model_values, weights, model_run_indices
        ) - resampled_means(baseline_values, weights, baseline_run_indices)
        low, high = percentile_range(resampled_gaps)
        gaps[metric] = {
            "gap": float(model_values.mean() - baseline_values.mean()),
            "low": low,
            "high": high,
            # A range that does not include 0 means the gap is unlikely to be luck.
            "significant": low > 0 or high < 0,
        }
    return gaps


def combined_points_by_level(
    runs_by_model: dict[str, ModelRuns],
    level_names: dict[int, str] = BOT_LEVEL_NAMES,
    samples: int = BOOTSTRAP_SAMPLES,
) -> dict[str, dict[str, CombinedPoints | None]]:
    """Combine every model's points rate over its runs, per group of bot levels.

    Args:
        runs_by_model: Each model's training runs, keyed by model name.
        level_names: Bot levels to report, mapping level number to its display name.
        samples: Number of bootstrap samples.

    Returns:
        Model name -> level group label -> the output of combined_points.
    """
    groups = bot_level_groups(level_names)
    return {
        model: {
            label: combined_points(runs, levels, samples) for label, levels in groups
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


def combined_points_table_lines(
    points: dict[str, dict[str, CombinedPoints | None]],
    label: str = ALL_LEVELS_LABEL,
) -> list[str]:
    """Build the printed table of per-run and combined points rates for one level group.

    Args:
        points: The output of combined_points_by_level.
        label: The level group to show, for example "All levels" or "Hard".

    Returns:
        The table's lines: a header, then one line per model.
    """
    # Results for this level group, skipping models with no games.
    results = [
        result for levels in points.values() if (result := levels[label]) is not None
    ]
    most_runs = max((len(result["per_run"]) for result in results), default=0)
    name_width = max((len(model) for model in points), default=0) + 2

    run_headers = "".join(
        f"{f'Run {i}':>{RUN_COLUMN_WIDTH}}" for i in range(1, most_runs + 1)
    )
    lines = [f"{'':<{name_width}}{run_headers}   Combined [95% range] (games)"]
    for model, levels in points.items():
        result = levels[label]
        if result is None:
            lines.append(f"{model:<{name_width}}  no games")
            continue
        per_run = "".join(
            f"{rate:>{RUN_COLUMN_WIDTH}.0%}" for rate in result["per_run"]
        )
        # Models with fewer runs get blank cells, so the Combined column lines up.
        padding = " " * RUN_COLUMN_WIDTH * (most_runs - len(result["per_run"]))
        combined = (
            f"{result['points_rate']:.0%} [{result['low'] * 100:.0f}-{result['high']:.0%}]"
            f" ({result['games']})"
        )
        lines.append(f"{model:<{name_width}}{per_run}{padding}   {combined}")
    return lines


def main() -> None:
    """Parse the command line, print both tables and optionally save them."""
    parser = argparse.ArgumentParser(
        description="Points rates and gaps combined over several training runs."
    )
    add_models_argument(
        parser,
        "a model's name and one training run's results; repeat the name "
        "once per run; the first model is the baseline",
    )
    add_all_pairs_argument(parser)
    add_out_argument(parser)
    args = parser.parse_args()

    runs_by_model = load_runs_by_model(group_runs_by_model(args.models))
    single_run_models = [m for m, runs in runs_by_model.items() if len(runs) == 1]

    points = combined_points_by_level(runs_by_model)
    print(f"Points rate per training run, {ALL_LEVELS_LABEL.lower()}")
    print("\n".join(combined_points_table_lines(points)))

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
                "models": points,
                "comparisons": all_pair_gaps,
            },
            args.out,
        )
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
