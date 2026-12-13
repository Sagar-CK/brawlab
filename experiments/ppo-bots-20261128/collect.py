"""Collect the two training fixtures using the offline Boat runner and its input/action audits."""
from argparse import ArgumentParser
from array import array
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

PARENT_SHA = "b23cb18ea5281dbc80f32ed99eca93cdd31e29408645d51f7d99ecafdc15d9c9"
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent / "same-day-evaluator"


class LoggedSampler:
    """Keep the probability actually passed to numpy when selecting each action."""
    def __init__(self, generator, log):
        self.generator = generator
        self.log = log

    def choice(self, count, *, p):
        mask = self.generator.choice(count, p=p)
        self.log.append(math.log(p[mask]))
        return mask


def collect(trial, *, folder=ROOT, parent_sha=PARENT_SHA, checkpoint=None, step=54573, instances=2,
            label="ppo-parent", source=None, runner_sha="cf10941dc582a26ff56a2534e0b35c6eb05a1e33da897fd9c1354031f5c6a52b",
            schedule_sha="eb87f4a4062b3778eb14ad945d4874ee7df3d26abcbc6f94617a74b40645f641",
            rolling_benchmark=None):
    base = REPO.parent
    sys.path.insert(0, str(REPO))
    from brawl_lab import state_play_cpu

    src = spec_from_file_location("boat_runner", source or REPO / "run-shared.py")
    runner = module_from_spec(src)
    src.loader.exec_module(runner)
    if runner.sha(source or REPO / "run-shared.py") != runner_sha:
        raise ValueError("Boat runner changed")
    schedule = folder / "schedule.json"
    if runner.sha(schedule) != schedule_sha:
        raise ValueError("the approved training fixtures changed")
    checkpoint = checkpoint or folder / "parent.pt"
    if runner.sha(checkpoint) != parent_sha:
        raise ValueError("wrong starting checkpoint")
    spec = runner.read(runner.SPEC)
    spec["arms"].append(dict(name=label, checkpoint=str(checkpoint), sha256=parent_sha, step=step, width=256))
    spec["schedules"]["remaining"] = dict(path=str(schedule), sha256=runner.sha(schedule))

    class RolloutPlayer(state_play_cpu.CpuPlayer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if (self.mode, self.temperature, self.commit) != ("sample", 1, 1):
                raise ValueError("PPO needs one sampled action per decision")
            self.log["action_logp"] = array("d")
            self.rng = LoggedSampler(self.rng, self.log["action_logp"])

        def save(self, path, meta):
            if len(self.log["action_logp"]) != len(self.log["mask"]):
                raise ValueError("missing per-decision probability")
            super().save(path, {**meta, "behavior_sha256": parent_sha})

    state_play_cpu.CpuPlayer = RolloutPlayer
    runner.OUT = folder
    apps = folder / "apps"
    if not apps.exists():
        apps.symlink_to(base / "linux-study/apps", target_is_directory=True)
    entries = runner.read(schedule)
    task = SimpleNamespace(arm=label, setup=",".join(dict.fromkeys(e["setup_id"] for e in entries)), reverse=False,
                           trial=trial, deadline=time.time() + 3600)
    with (base / "linux-study/benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if list((folder / "diagnostics").glob("*/result.json")):
            raise ValueError("this batch has already been accepted")
        if rolling_benchmark is None:
            runner.benchmark(task, spec, list(runner.lanes(instances, spec)))
        else:
            rolling_benchmark(runner, task, spec)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trial", default="adaptive-ppo-01")
    collect(parser.parse_args().trial)
