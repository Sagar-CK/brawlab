"""One fresh return-weighted run using the archived four-hour control recipe."""
import json
import os
from importlib.util import find_spec
from pathlib import Path
import tempfile
import time

import modal

from cloud.long_imitation import PARENT, PARENT_MODEL, PARENT_STEP, POLICY_SHA, SOURCE_SHA, digest, read, write
from cloud.short_history import options, volume

app = modal.App("brawl-lab-success-weighted")
STUDY = "success-weighted-20261126"
MODEL = "w256-h32-entity-s101"
BASE_TARGETS = 1348193064


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"frozen source no longer has exactly one occurrence of {old!r}")
    return source.replace(old, new)


def study_sources(parent):
    """Add label weights to the archived dataset and loss; preserve the actual model and sampler."""
    if digest(parent) != SOURCE_SHA:
        raise ValueError("unexpected plain-imitation archive")
    source = dict(parent)
    source["success_weights.py"] = Path(find_spec("brawl_lab.success_weights").origin).read_text()
    data = replace_once(source["v6_data.py"], "from . import state_v6 as v6",
                        "from . import state_v6 as v6, success_weights")
    data = replace_once(data, "def checked_record(reader, entry, vocab, assets):",
                        "def checked_record(reader, entry, vocab, assets, *, with_success=False):")
    data = replace_once(data, "    rec = v6.record_from_npz(raw, vocab, assets)",
                        '    rec = v6.record_from_npz(raw, vocab, assets)\n    if with_success:\n'
                        '        rec["success"] = success_weights.recording_weights(raw)')
    data = replace_once(data, "checked_record(self.reader, self.groups[group][index], self.vocab, self.assets)",
                        "checked_record(self.reader, self.groups[group][index], self.vocab, self.assets, with_success=True)")
    data = replace_once(data, '    c["start"] = start',
                        '    c["start"] = start\n    if "success" in rec:\n'
                        '        c["success"] = rec["success"][start:start + span, view]')
    source["v6_data.py"] = replace_once(data, "    b = v6.batch_tensors(chunks)",
                                        '    b = v6.batch_tensors(chunks)\n    if "success" in chunks[0]:\n'
                                        '        b["success"] = torch.from_numpy(np.stack([c["success"] for c in chunks]))')
    train = replace_once(source["train_v6.py"], '"train_v6.py", "v6_tracking.py")',
                         '"train_v6.py", "v6_tracking.py", "success_weights.py")')
    train = replace_once(train, '        denom = all_valid.sum((0, 1)).to(a.device).clamp(min=1)',
                         '        target_weights = data.success_weights.aligned_weights(batch.pop("success"), all_valid).to(a.device)\n'
                         '        denom = target_weights.sum((0, 1)).clamp(min=1e-8)')
    train = replace_once(train, '(per * valid).sum((0, 1))',
                         '(per * target_weights[lo:lo + a.micro_batch]).sum((0, 1))')
    train = replace_once(train, 'endpoint_due = allocation.due(update_seconds) if allocation else False',
                         'endpoint_due = allocation.due_for_step(step, update_seconds) if allocation else False')
    source["train_v6.py"] = train
    return source


@app.function(**options)
def train():
    origin = time.monotonic()
    import brawl_lab
    from brawl_lab.allocation_endpoints import AllocationEndpoints

    root = Path("/vol/runs") / STUDY
    root.mkdir(exist_ok=False)
    try:
        parent = read(PARENT / "complete.json")
        assert (parent["sha256"], parent["step"], parent["targets_seen"]) == (POLICY_SHA, PARENT_STEP, BASE_TARGETS)
        archived = {p.name: p.read_text() for p in (PARENT_MODEL / "source").glob("*.py")}
        source = study_sources(archived)
        code = Path(tempfile.mkdtemp(prefix="weighted-source-"))
        for name, contents in source.items():
            (code / name).write_text(contents)
        brawl_lab.__path__.insert(0, str(code))
        from brawl_lab import train_v6

        args = read(PARENT / "call.json")["args"].copy()
        assert "--resume" not in args and "--init" not in args
        args[args.index("--out") + 1] = str(root / MODEL)
        args[args.index("--wandb-group") + 1] = STUDY
        write(root / "call.json", dict(call_id=modal.current_function_call_id(), started=time.time(), args=args,
              baseline_sha256=POLICY_SHA, parent_source_sha256=SOURCE_SHA, weighted_source_sha256=digest(source),
              max_steps=PARENT_STEP, max_seconds=14400))
        volume.commit()
        scratch = tempfile.mkdtemp(prefix="weighted-wandb-")
        os.environ["WANDB_DIR"] = os.environ["BRAWL_LAB_WANDB_DIR"] = scratch
        expected = read(PARENT_MODEL / "config.json")["data"].copy()
        expected.pop("implementation_sha256")

        class MatchedClock(AllocationEndpoints):
            def due_for_step(self, step, elapsed):
                if step == PARENT_STEP:
                    # The final candidate can seal early when it matches control exposure.
                    assert len(self.records) == 1
                    self.allowance = self.deadlines[-1]
                return self.due(elapsed)

        clock = MatchedClock(origin, [7200, 14400], 300, commit=volume.commit)
        train_v6.main(args, allocation=clock, expected_data=expected)
        assert clock.finished
        final = clock.records[-1]
        assert final["step"] <= PARENT_STEP
        if final["step"] == PARENT_STEP:
            assert final["targets_seen"] == BASE_TARGETS
        write(root / "complete.json", dict(final, matched_exposure=final["step"] == PARENT_STEP))
        return final
    except Exception as error:
        write(root / "failure.json", {"error": repr(error)})
        raise
    finally:
        volume.commit()
