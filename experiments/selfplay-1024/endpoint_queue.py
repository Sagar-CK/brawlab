"""Run the original endpoint fixtures with bounded parallelism on the eight assigned lanes."""
import time


def run_queue(rolling, max_active, runner, jobs, lane_dirs, cp, model, env, shared_policy, arm, spec, schedule, root):
    groups = [[j for j in jobs if j.group == g] for g in range(1, max(j.group for j in jobs) + 1)]
    pending = {name: [] for name in lane_dirs}
    done = set()
    for g, group in enumerate(groups, 1):
        trial = group[0].trial
        work = trial.parents[1]
        if any(p.parent != trial for p in work.glob("diagnostics/*/result.json")):
            raise ValueError("another evaluator has already accepted this group")
        trial.mkdir(parents=True, exist_ok=True)
        rolling.checked_write(work / "schedule.json", schedule[(g - 1) * 8 : g * 8])
        if (root / "tick-inputs-enabled.json").exists():
            rolling.checked_write(work / "tick-inputs.json", rolling.read(root / "tick-inputs-enabled.json"))
        rolling.checked_write(
            trial / "plan.json",
            dict(
                arm=arm["name"],
                instances=len(group),
                assignments=[[j.entry] for j in group],
                shared_policy=True,
                yield_game=True,
                study_games_counted=0,
            ),
        )
        for j in group:
            # During recovery, a live-directory remnant belongs to at most one group per lane.
            area = lane_dirs[j.lane][1]
            if area.exists() and (
                (area / "rolling-owner.json").exists() and rolling.read(area / "rolling-owner.json")["group"] != g
            ):
                area = None
            if rolling.resume_lane(runner, j, area, arm, spec):
                done.add((g, j.lane))
            else:
                pending[j.lane].append(j)
        if all((g, j.lane) in done for j in group):
            rolling.publish_group(group, arm)
        elif (trial / "result.json").exists():
            raise ValueError("group receipt exists without its accepted fixtures")
    # Each fixture keeps its original lane even when it waits for memory.
    if not 1 <= max_active <= len(lane_dirs):
        raise ValueError("Invalid endpoint concurrency")
    active = {}
    try:
        while len(done) < len(jobs):
            stats = runner.resources()
            if (
                stats["available_gib"] < 1.5
                or stats["memory_full_stall_pct"] > 2
                or stats["free_disk_gib"] < 25
            ):
                raise RuntimeError(f"evaluator resource floor reached: {stats}")
            if any((j.trial.parents[1] / "STOP").exists() for j in jobs):
                raise RuntimeError("manual STOP present")
            for name in tuple(active):
                game = active[name]
                if game.poll(runner):
                    game.finish(runner, arm, spec)
                    done.add((game.job.group, name))
                    group = groups[game.job.group - 1]
                    if all((j.group, j.lane) in done for j in group):
                        rolling.publish_group(group, arm)
                    del active[name]
            # Start one waiting fixture per poll, keeping its original lane and group.
            waiting = (name for name in lane_dirs if name not in active and pending[name])
            if len(active) < max_active:
                name = min(waiting, key=lambda lane: pending[lane][0].group, default=None)
                if name is not None:
                    job = pending[name].pop(0)
                    app, area = lane_dirs[name]
                    active[name] = rolling.Playing(runner, job, app, area, cp, model, env, shared_policy, arm)
            rolling.write(
                root / f"rolling-{jobs[0].trial.parents[1].name.split('-')[0]}.json",
                dict(
                    accepted=len(done),
                    total=len(jobs),
                    active=len(active),
                    checkpoint=arm["sha256"],
                    time=time.time(),
                ),
            )
            if active:
                time.sleep(1)
    finally:
        for game in active.values():
            game.stack.close()
