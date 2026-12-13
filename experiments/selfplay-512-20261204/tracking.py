"""Sync verified continuation metrics to a separate study run."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"runs"/HERE.name
sys.path.insert(0,str(HERE.parent/"ppo4096-followup-20261202"))
from track import flatten, sync

def main():
    plan=json.loads((HERE/"schedule.json").read_bytes())
    events=[(0,{"training/total_selfplay_games":256, "training/new_games":0})]
    for batch in json.loads((ROOT/"audited-rounds.json").read_bytes()):
        n, update = batch["round"],batch["update"]
        receipt=json.loads((ROOT/f"update-{n:02d}/complete.json").read_bytes())
        last=receipt["history"][-1]
        row={"training/total_selfplay_games":n*8,"training/new_games":(n-32)*8,"training/mean_return":batch["mean_return"],
             "training/actions":batch["actions"],"training/optimizer_steps":update["policy_updates"],
             "training/checkpoint_step":update["checkpoint_step"],"training/update_seconds":update["seconds"],
             "training/post_behavior_kl":update["post_update_behavior_kl"]}
        row.update({"update_last/"+k:v for k,v in last.items() if isinstance(v,(float,int))})
        events.append((n-32,row))
    if (ROOT/"endpoint-review.json").exists():
        review=json.loads((ROOT/"endpoint-review.json").read_bytes())
        row={}
        for name,metrics in {**review["transfer"],**{"development-"+k:v for k,v in review["development"].items()}}.items():
            row.update(flatten(metrics,"eval/"+name+"/"))
        events.append((33,row))
    sync("sp512b02","Second self-play block against frozen self-play-256",
         {"schedule_sha256":hashlib.sha256((HERE/"schedule.json").read_bytes()).hexdigest(),
          "initial_policy":plan["parent"],"initial_optimizer":plan["optimizer"],"additional_training_games":256,
          "endpoint_games":210},events,group=HERE.name)

if __name__=="__main__":
    main()
