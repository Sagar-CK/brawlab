"""Verify the resumed chain, both players' controls and the training returns."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]/"runs"/HERE.name
BASELINE = ROOT.parent/"selfplay-256-20261203/update-32"
sys.path.insert(0,str(HERE.parent/"ppo4096-followup-20261202"))
import audit_selfplay as original
from collect_selfplay import digest

def read(path):
    return json.loads(path.read_bytes())

def audit():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert digest(HERE/"schedule.json")=="765f11c225f15c3132d94e1c1a4ddd8ecb5d08f44519dcecb02574c0ccfe7ec6"
    plan = read(HERE/"schedule.json")
    original.ROOT = ROOT
    learner = frozen = plan["parent"]
    assert digest(BASELINE/"policy.pt")==frozen and digest(BASELINE/"optimizer.pt")==plan["optimizer"]
    assert digest(BASELINE/"complete.json")==plan["parent_receipt"]
    step = read(BASELINE/"complete.json")["checkpoint_step"]
    weights = torch.load(BASELINE/"policy.pt",map_location="cpu",weights_only=True,mmap=True)
    checked = []
    for n,entries in enumerate(plan["rounds"],33):
        update = ROOT/f"update-{n:02d}"
        if not (update/"archive-sha256.json").exists():
            break
        train = ROOT/f"train-{n:02d}"
        for folder in (train,update):
            assert all(digest(folder/name)==h for name,h in read(folder/"archive-sha256.json").items())
        row = original.audit_batch(n,entries,learner,frozen,weights)
        receipt = read(update/"complete.json")
        assert receipt["round"]==512+n and receipt["games"]==8 and receipt["actions"]==row["actions"]
        assert receipt["parent_sha256"]==learner and receipt["opponent_sha256"]==frozen
        assert receipt["manifest_sha256"]==digest(train/"batch-01/rollouts/manifest.json")
        assert receipt["policy_updates"]>0 and receipt["checkpoint_step"]==step+receipt["policy_updates"]
        assert len(receipt["replay_checks"])==8 and all(r["max_absolute_logp_error"]<=.01 and
                r["mean_absolute_logp_error"]<=.0003 for r in receipt["replay_checks"])
        step,learner = receipt["checkpoint_step"],receipt["checkpoint_sha256"]
        assert digest(update/"policy.pt")==learner and digest(update/"optimizer.pt")==receipt["optimizer_sha256"]
        opt = torch.load(update/"optimizer.pt",map_location="cpu",weights_only=True,mmap=True)
        assert opt["checkpoint_sha256"]==learner and opt["actor"]["state"] and opt["critic"]["state"]
        row["update"]={k:receipt[k] for k in ("policy_updates","checkpoint_step","checkpoint_sha256","optimizer_sha256","seconds","post_update_behavior_kl")}
        checked.append(row)
    ROOT.mkdir(parents=True,exist_ok=True)
    dest = ROOT/"audited-rounds.json"
    part = dest.with_suffix(".tmp")
    part.write_text(json.dumps(checked,indent=2)+"\n")
    part.replace(dest)
    print(f"Verified {len(checked)*8}/256 additional training games and {len(checked)}/32 saved updates.")

if __name__=="__main__":
    audit()
