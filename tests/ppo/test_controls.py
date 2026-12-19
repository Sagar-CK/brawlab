"""Checks for both single-seed controls. No credentials, game or Modal calls."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from brawl_lab import ppo_pilot
from brawl_lab.ppo_v6 import digest

HERE = Path(__file__).resolve().parents[2] / "experiments/ppo-controls-20261216"


def load(name):
    spec = importlib.util.spec_from_file_location(f"control_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_second_half_uses_fresh_seeds_and_balanced_slots():
    freeze = load("freeze")
    original = freeze.read(freeze.ORIGINAL / "through-4096.json")
    banks = [freeze.read(freeze.BANKS / file) for file in ("development-bank.json", "final-bank.json")]
    rounds = freeze.extend(original, banks)
    assert len(rounds) == 1024 and rounds[:512] == original["train_rounds"]
    forbidden = {r[k] for bank in banks for r in bank["setups"] for k in ("seed", "policy_rng_seed")}
    seeds, pairs = set(), set()
    for batch in rounds:
        assert [(r["opponent_level"], r["policy_slot"]) for r in batch] == [
            (level, slot) for level in range(5, 9) for slot in (0, 1)]
        for left, right in zip(batch[::2], batch[1::2], strict=True):
            assert left["seed"] == right["seed"] == left["policy_rng_seed"] == right["policy_rng_seed"] - 1
            assert left["legends"] == right["legends"]
            assert left["difficulty"] == right["difficulty"][::-1]
            pair = (left["stage"], *sorted(left["legends"]))
            assert pair not in pairs
            pairs.add(pair)
        for row in batch:
            assert row["policy_rng_seed"] not in seeds | forbidden
            seeds.add(row["policy_rng_seed"])


@pytest.mark.parametrize("coefficient,wrong_start", [(0.02, False), (0, True), (-1, False)])
def test_check_initial_policy_and_reference_before_loading_weights(tmp_path, coefficient, wrong_start):
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"untrusted")
    plan = dict(seed=101, train_rounds=[[]], reference_kl_coefficient=coefficient,
                parent_sha256="wrong" if wrong_start else digest(parent))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(behavior_sha256=digest(parent), games=[])))
    with pytest.raises(ValueError, match="reference"):
        ppo_pilot.train_round(plan, 1, parent, None, tmp_path, tmp_path, device="cpu")


def test_scratch_ignores_all_learned_weights(tmp_path, monkeypatch):
    from brawl_lab import state_v6
    freeze = load("freeze")
    monkeypatch.setattr(state_v6, "Policy", lambda vocab, assets, **cfg: torch.nn.Linear(4, 2))

    def restore(checkpoint):
        model = torch.nn.Linear(4, 2)
        model.load_state_dict(checkpoint["model"])
        return model

    monkeypatch.setattr(state_v6, "load_checkpoint", restore)
    parent = dict(format="v6", input_precision="x", config={}, assets={}, vocab={},
                  model={"weight": torch.ones(2, 4)}, step=54573, ppo={"round": 1})
    freeze.initialize(tmp_path / "p1.pt", parent, 101)
    parent["model"]["weight"].zero_()
    freeze.initialize(tmp_path / "p2.pt", parent, 101)
    c1, c2 = [torch.load(tmp_path / name, weights_only=True) for name in ("p1.pt", "p2.pt")]
    assert c1["step"] == 0 and "ppo" not in c1
    assert torch.equal(c1["model"]["weight"], c2["model"]["weight"])
    assert not torch.equal(c1["model"]["weight"], parent["model"]["weight"])


def test_resume_skips_completed_training_and_reuses_partial_evaluation(tmp_path, monkeypatch):
    runner = load("run")
    root = tmp_path / "A"
    root.mkdir()
    plan = dict(train_rounds=[[], []], training_games=16, evaluation_after_games=[16], final_after_games=[16])
    calls = []
    monkeypatch.setattr(runner, "preflight", lambda *args: None)

    def train(root, plan, n):
        path = root / f"round-{n:02d}"
        if not path.exists():
            calls.append(("train", n))
            path.mkdir()
        return path

    def evaluate(root, n, release, action):
        marker = release / (action + ".json")
        if not marker.exists():
            marker.touch()
            calls.append((action, n))
            if action == "final-03":
                raise InterruptedError

    monkeypatch.setattr(runner, "train", train)
    monkeypatch.setattr(runner, "evaluate", evaluate)
    with pytest.raises(InterruptedError):
        runner.run(root, plan)
    assert not (root / "finished").exists()
    runner.run(root, plan)
    assert calls == [("train", 1), ("train", 2), ("dev", 2)] + [(f"final-{i:02d}", 2) for i in range(1, 11)]
    assert (root / "finished").exists()


def test_published_control_results(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    results = load("results")
    study = results.plans(results.SCRATCH)
    for arm, plan in study.items():
        raw = (json.dumps(plan, separators=(",", ":")) + "\n").encode()
        assert results.hashlib.sha256(raw).hexdigest() == results.PLAN[arm]
    training = results.rows("training.csv")
    matches = results.rows("matches.csv")
    assert results.verify(study, training, matches) == [
        ("A", 4096, 48040525, 666, 15, 19, 279, 3, 18),
        ("B", 4096, 14259568, 12, 6, 682, 0, 0, 300),
        ("B", 8192, 37713617, 15, 52, 633, 1, 5, 294),
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        results.verify(study, training, matches + matches[:1])
    with pytest.raises(ValueError):
        results.verify(study, training, [dict(matches[0], seed=-1), *matches[1:]])
