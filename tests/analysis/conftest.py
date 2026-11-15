"""Shared pytest setup for the analysis/ script tests.

analysis/ is a folder of scripts, not a package. Running a script there puts the
folder on sys.path, which is how the scripts import arena_eval_utils.py. pytest loads
this file before the test modules, so tests can import the scripts the same way,
for example `import win_rate_ranges`.
"""

import json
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
def write_fake_report() -> Callable[..., None]:
    """Provide a function that writes a fake arena report.json.

    Returns:
        A function write(folder, wins_per_level, matches_per_level=30). Each level
        gets matches_per_level complete matches with seeds 0, 1, 2, ...; the first
        `wins` of them are wins and the rest are losses. One crashed match and one
        unfinished match are added as well, which the loader must skip.
    """

    def write(
        folder: Path, wins_per_level: dict[int, int], matches_per_level: int = 30
    ) -> None:
        """Write the fake report.json into a new folder.

        Args:
            folder: Folder to create; report.json is written inside it.
            wins_per_level: Number of wins for each bot level.
            matches_per_level: Number of complete matches per level.
        """
        matches: list[dict[str, Any]] = [
            {
                "seed": seed,
                "level": level,
                "complete": True,
                "outcome": "win" if seed < wins else "loss",
            }
            for level, wins in wins_per_level.items()
            for seed in range(matches_per_level)
        ]
        matches.append({"seed": 999, "level": 6, "error": "crashed"})
        matches.append({"seed": 998, "level": 6, "complete": False, "outcome": "loss"})
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps({"matches": matches}))

    return write
