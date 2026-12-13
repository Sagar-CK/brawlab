"""Time-budget checkpoints measured from entry to the allocated GPU task."""
import hashlib
import json
import math
import time


class AllocationEndpoints:
    def __init__(self, origin, deadlines, save_allowance, clock=time.monotonic, commit=None):
        self.clock = clock
        self.commit = commit
        self.origin = origin
        self.deadlines = tuple(deadlines)
        self.allowance = save_allowance
        if not math.isfinite(origin) or origin > clock():
            raise ValueError("invalid allocation start")
        if not self.deadlines or self.allowance <= 0 or any(
                b - a <= self.allowance for a, b in zip((0, *self.deadlines), self.deadlines)):
            raise ValueError("endpoints must leave time to train and save")
        self.records = []

    def elapsed(self):
        return self.clock() - self.origin

    def due(self, elapsed=None):
        deadline = self.deadlines[len(self.records)]
        elapsed = self.elapsed() if elapsed is None else elapsed
        if elapsed >= deadline:
            raise TimeoutError(f"missed {deadline}s allocation checkpoint")
        return elapsed >= deadline - self.allowance

    @property
    def finished(self):
        return len(self.records) == len(self.deadlines)

    def record(self, path, step, targets, update_seconds, validation):
        deadline = self.deadlines[len(self.records)]
        if not deadline - self.allowance <= update_seconds < deadline:
            raise ValueError("update ended outside checkpoint window")
        with path.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        saved = self.elapsed()
        if saved >= deadline:
            raise TimeoutError(f"checkpoint not sealed within {deadline}s allocation")
        self.records.append(dict(endpoint_seconds=deadline, step=step, targets_seen=targets,
                                 update_seconds=update_seconds, saved_seconds=saved, checkpoint=path.name,
                                 sha256=checksum, validation=validation))
        summary = path.parent / "allocation-endpoints.json"
        tmp = summary.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records, indent=2) + "\n")
        tmp.replace(summary)
        if self.commit:
            self.commit()
        if self.elapsed() >= deadline:
            raise TimeoutError(f"checkpoint not persisted within {deadline}s allocation")
