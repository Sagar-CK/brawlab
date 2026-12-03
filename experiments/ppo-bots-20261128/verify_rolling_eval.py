"""Rehearse lane reuse, an interruption, full raw validation and score publication using played games."""

from collections import Counter
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import rolling_eval as queue


def rehearse(source):
    base = source.parent
    repo = base / "same-day-evaluator"
    sys.path.insert(0, str(repo))
    path = base / "success-weighted-20261126/resume-20261125/run-shared.py"
    spec = importlib.util.spec_from_file_location("reference_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    assert runner.sha(path) == "b0b1021c88aaf4dd873e1e19df48e1c8c72edd71f095fdcab548a4eaf66c4b40"
    settings = runner.read(runner.SPEC)
    schedule = queue.read(source / "study.json")["evaluation"]
    cp = source / "round-64/policy.pt"
    release = queue.read(cp.with_name("complete.json"))
    arm = dict(
        name="ppo-eval512-64",
        checkpoint=str(cp),
        sha256=release["checkpoint_sha256"],
        step=release["checkpoint_step"],
    )
    assert runner.sha(cp) == arm["sha256"]
    launched = Counter()

    class Replay:
        """Reopen the original raw game and sidecar in place of launching Wine."""

        def __init__(self, runner, job, app, area, cp, model, env, shared, arm):
            self.job, self.area, self.stack = job, area, ExitStack()
            self.polls = 1 + int(job.lane[-1]) % 4
            launched[job.group, job.lane] += 1
            area.mkdir()
            queue.write(
                area / "rolling-owner.json", dict(checkpoint=arm["sha256"], group=job.group, entry=job.entry)
            )
            (area / "autoplay.json").write_bytes(job.config)
            (area / "warp.json").write_bytes(job.warp)
            prior = next((source / f"eval512-{job.group:02d}").glob("diagnostics/*/result.json")).parent
            (area / "matches").symlink_to(prior / job.lane / "matches", target_is_directory=True)

        def poll(self, runner):
            if interrupt and sum(launched.values()) >= 17:
                raise InterruptedError("rehearsal interrupt")
            self.polls -= 1
            return self.polls <= 0

        def finish(self, runner, arm, spec):
            self.area.rename(self.job.area)
            queue.accept(runner, self.job, arm, spec)

    with tempfile.TemporaryDirectory(prefix="ppo-rolling-rehearsal-") as tmp:
        root = Path(tmp)
        for prior in source.glob("eval512-??"):
            (root / prior.name).symlink_to(prior)
        jobs = queue.fixtures(root, schedule)
        dirs = {j.lane: (None, root / j.lane) for j in jobs}
        args = (runner, jobs, dirs, cp, None, {}, None, arm, settings, schedule, root)
        with (
            patch.object(queue, "Playing", Replay),
            patch.object(
                queue, "time", SimpleNamespace(time=time.time, time_ns=time.time_ns, sleep=lambda _: None)
            ),
        ):
            interrupt = True
            try:
                queue.run_queue(*args)
            except InterruptedError:
                pass
            else:
                raise AssertionError("resume path was not exercised")
            interrupt = False
            queue.run_queue(*args)
            queue.run_queue(*args)
        assert len(launched) == 70 and set(launched.values()) == {1}
        for n in range(1, 10):
            [prior] = (root / f"eval512-{n:02d}").glob("diagnostics/*/result.json")
            [new] = (root / f"eval1024-{n:02d}").glob("diagnostics/*/result.json")
            assert queue.read(prior)["matches"] == queue.read(new)["matches"]
        assert queue.read(root / "rolling-eval1024.json")["accepted"] == 70
        print(
            json.dumps(
                dict(
                    fixtures=len(jobs),
                    repeated=0,
                    group_receipts=9,
                    prior_rows_equal=True,
                    config_sha256=queue.config_digest(jobs),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    rehearse(Path(sys.argv[1]).resolve())
