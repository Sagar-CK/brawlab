"""Recheck archived eight-game updates against the previous endpoint on the Mac."""
import argparse
import json
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent


def main(workspace, archive):
    if not __debug__:
        raise RuntimeError("Enable assertions for the recording audit")
    sys.path[:0] = [str(workspace), str(workspace/"experiments/ppo4096-followup-20261202")]
    import audit_selfplay as original
    from collect_selfplay import digest
    read = original.read
    original.ROOT = archive
    plan = read(HERE/"schedule.json")
    assert digest(HERE/"schedule.json") == "9925212ddb178479875a759f1300de33b5decd9a6b9f1e77130b88c6d8f73780"
    base = workspace/"runs/selfplay-512-20261204/update-64"
    assert digest(base/"complete.json") == plan["parent_receipt"]
    assert digest(base/"optimizer.pt") == plan["optimizer"]
    learner = frozen = plan["parent"]
    assert digest(base/"policy.pt") == learner
    weights = torch.load(base/"policy.pt", map_location="cpu", weights_only=True, mmap=True)
    step = read(base/"complete.json")["checkpoint_step"]
    results = []
    for n, entries in enumerate(plan["rounds"], 65):
        update = archive/f"update-{n}"
        if not (update/"archive-sha256.json").is_file():
            break
        if n == 97:
            frozen = learner
            weights = torch.load(archive/"update-96/policy.pt", map_location="cpu", weights_only=True, mmap=True)
        train = archive/f"train-{n}"
        for d in (train, update):
            assert all(digest(d/f) == h for f,h in read(d/"archive-sha256.json").items())
        row = original.audit_batch(n, entries, learner, frozen, weights)
        rec = read(update/"complete.json")
        assert (rec["parent_sha256"], rec["opponent_sha256"]) == (learner, frozen)
        assert (rec["round"],rec["games"],rec["actions"]) == (512+n,8,row["actions"])
        assert rec["manifest_sha256"] == digest(train/"batch-01/rollouts/manifest.json")
        assert rec["policy_updates"] > 0 and rec["checkpoint_step"] == step+rec["policy_updates"]
        assert len(rec["replay_checks"]) == 8 and all(
            r["max_absolute_logp_error"] <= .01 and r["mean_absolute_logp_error"] <= .0003 for r in rec["replay_checks"])
        step, learner = rec["checkpoint_step"], rec["checkpoint_sha256"]
        assert digest(update/"policy.pt") == learner and digest(update/"optimizer.pt") == rec["optimizer_sha256"]
        opt = torch.load(update/"optimizer.pt", map_location="cpu", weights_only=True, mmap=True)
        assert opt["checkpoint_sha256"] == learner and opt["actor"]["state"] and opt["critic"]["state"]
        results.append(dict(round=n, learner=learner, opponent=frozen, training=row, step=step, seconds=rec["seconds"]))
    archive.mkdir(parents=True, exist_ok=True)
    out = archive/"training-audit.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2)+"\n")
    tmp.replace(out)
    print(f"Verified {len(results)*8}/512 new games and {len(results)}/64 updates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("workspace", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    main(args.workspace, args.archive)
