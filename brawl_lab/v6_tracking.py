"""Native W&B tracking from the training process; checkpoints and recordings stay local."""
import json
import os


def flatten(prefix, value):
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(flatten(f"{prefix}/{key}", item))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(flatten(f"{prefix}/{index}", item))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = value
    return out


class Tracking:
    def __init__(self, args, config, first, history, run_id=None):
        self.run = None
        self.id = run_id
        if not args.wandb_project:
            return
        import wandb
        identity = args.out / "wandb-run.json"
        if not run_id and identity.exists():
            run_id = json.loads(identity.read_text())["id"]
        self.run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, group=args.wandb_group,
                              name=args.out.name, id=run_id, resume="allow" if run_id else None,
                              dir=os.environ.get("BRAWL_LAB_WANDB_DIR") or str(args.out),
                              config=config, tags=["v6", "native"],
                              settings=wandb.Settings(console="off", disable_code=True, disable_git=True))
        self.id = self.run.id
        self.run.define_metric("train/step")
        self.run.define_metric("val/step")
        self.run.define_metric("train/*", step_metric="train/step")
        self.run.define_metric("val/*", step_metric="val/step")
        self.run.summary.update({"tracking_transport": "native trainer", "resumed_from_step": first,
                                 "training_state": "running"})
        tmp = identity.with_suffix(".tmp")
        tmp.write_text(json.dumps({"id": self.id, "url": self.run.url}) + "\n")
        tmp.replace(identity)
        if first and not self.run.resumed:
            rows = {}
            path = args.out / "train.jsonl"
            for line in path.read_text().splitlines() if path.exists() else []:
                item = json.loads(line)
                if item["step"] <= first:
                    rows.setdefault(item["step"], {}).update(flatten("train", item))
            for item in history:
                if item["step"] <= first:
                    rows.setdefault(item["step"], {}).update(flatten("val", item))
            for step, metrics in sorted(rows.items()):
                self.run.log(metrics, step=step)
        print(json.dumps({"wandb_url": self.run.url, "wandb_id": self.id,
                          "tracking": "native", "resumed_from_step": first}), flush=True)

    def log(self, kind, metrics, commit=True):
        if self.run:
            self.run.log(flatten(kind, metrics), step=metrics["step"], commit=commit)

    def finish(self, complete, step):
        if self.run:
            self.run.summary.update({"training_complete": complete, "training_state": "complete" if complete else "paused",
                                     "training_step": step})
            self.run.finish()
