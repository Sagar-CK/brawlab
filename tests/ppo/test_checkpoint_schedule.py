import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDY_DIR = ROOT / "experiments/ppo-bots-20261128"
spec = importlib.util.spec_from_file_location("boat_ppo_controller", STUDY_DIR / "controller.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


def test_extended_fixtures_preserve_pilot_and_mirror_every_evaluation_batch():
    study = controller.read(STUDY_DIR / "extension.json")
    pilot = controller.read(STUDY_DIR / "study.json")
    assert study["train_rounds"][:4] == pilot["train_rounds"]
    training = [entry for group in study["train_rounds"] for entry in group]
    assert len(training) == len({r["policy_rng_seed"] for r in training}) == 256
    frozen = ROOT / "experiments/history-32-20261124/schedule.json"
    assert study["evaluation"] == pilot["evaluation"] == controller.read(frozen)
    assert study["evaluation_sha256"] == hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert not ({r["seed"] for r in training} & {r["seed"] for r in study["evaluation"]})
    for start in range(0, 70, 8):
        batch = study["evaluation"][start:start + 8]
        slots = Counter((r["setup_id"], r["policy_slot"]) for r in batch)
        assert all(slots[(setup, 0)] == slots[(setup, 1)] == 1 for setup, _ in slots)


def test_continuation_runs_to_256_with_three_evaluations_even_at_zero_points(monkeypatch, tmp_path):
    for filename in ("study.json", "extension.json"):
        (tmp_path / filename).write_bytes((STUDY_DIR / filename).read_bytes())
    monkeypatch.setattr(controller, "ROOT", tmp_path)
    sequence = []
    def train(number, study, set_phase, transfer):
        set_phase("packing")
        set_phase("updating")
        sequence.append(("train", number))
        return 2
    def evaluate(checkpoint, batch, study, transfer):
        sequence.append(("eval", checkpoint, batch))
        # The controller consumes completed fixture counts, independently of match points.
        return len(study["evaluation"][8*(batch-1):8*batch])
    monkeypatch.setattr(controller, "train", train)
    monkeypatch.setattr(controller, "evaluate", evaluate)
    for extension, filename in [(False, "status.json"), (True, "extension-status.json")]:
        controller.main(extension, tmp_path / filename)
    expected = []
    for number in range(1, 33):
        expected.append(("train", number))
        if number in (4, 16, 32):
            expected.extend(("eval", number, batch) for batch in range(1, 10))
    assert expected == sequence
    status = json.loads((tmp_path / "extension-status.json").read_text())
    assert (status["phase"], status["training_games"], status["evaluation_games"], status["updates"]) == ("complete", 256, 210, 64)
