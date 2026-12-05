"""Shared pytest setup for the analysis/ script tests.

analysis/ is a folder of scripts, not a package. Running a script there puts the
folder on sys.path, which is how the scripts import arena_eval_utils.py. pytest loads
this file before the test modules, so tests can import the scripts the same way,
for example `import win_rate_ranges`.
"""

import csv
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# tests/analysis/conftest.py -> repository root -> analysis/
ANALYSIS_DIR = Path(__file__).resolve().parents[2] / "analysis"

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))


@pytest.fixture
def fake_matches() -> Callable[..., dict[tuple[str, int], dict[str, Any]]]:
    """Provide a function that builds one model's games.

    Returns:
        A function build(outcomes, level=6): one setup per entry of outcomes, each
        entry being its (slot 0, slot 1) outcomes. A win has net damage +100 and
        stock margin +2, a loss the opposite, a draw 0.
    """

    def build(
        outcomes: list[tuple[str, str]], level: int = 6
    ) -> dict[tuple[str, int], dict[str, Any]]:
        sign = {"win": 1, "draw": 0, "loss": -1}
        return {
            (f"s{level}-{index:03d}", slot): {
                "setup_id": f"s{level}-{index:03d}",
                "policy_slot": slot,
                "seed": index,
                "level": level,
                "outcome": outcome,
                "stocks_taken": 1 + sign[outcome],
                "stocks_lost": 1 - sign[outcome],
                "damage_dealt": 200.0 + 50 * sign[outcome],
                "damage_taken": 200.0 - 50 * sign[outcome],
                "seconds": 120.0,
                "decision_ms": None,
            }
            for index, pair in enumerate(outcomes)
            for slot, outcome in enumerate(pair)
        }

    return build


@pytest.fixture
def write_csv() -> Callable[..., None]:
    """Provide a function that writes game rows to a CSV file.

    Returns:
        A function write(path, rows).
    """

    def write(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    return write
