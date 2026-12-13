"""Sync audited evaluation metrics and self-play receipts to separate W&B analyses."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
import tempfile
import time

import wandb

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"
PROJECT = "sagarck/brawl-lab"


def read(path):
    return json.loads(path.read_bytes())


def flatten(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        key = prefix + k
        if isinstance(v, dict):
            out.update(flatten(v, key + "/"))
        elif isinstance(v, (int, float)):
            out[key] = v
    return out


def sync(ident, name, config, rows, *, group="ppo4096-followup-20261202"):
    # Each sealed event has a fixed W&B history step, including after a retry.
    api = wandb.Api(timeout=30)
    runs = api.runs(PROJECT, filters={"name": ident}, per_page=1)
    cloud = next(iter(runs), None)
    # This study has at most 65 events. The sampled-history endpoint also
    # serves newly synced steps before W&B finishes indexing full scans.
    have = set() if cloud is None else {r["_step"] for r in cloud.history(samples=1000,keys=["verified"],pandas=False)}
    pending = [(step,row) for step,row in rows if step not in have]
    if pending:
        if have and min(step for step,_ in pending) < max(have):
            raise RuntimeError(f"Unexpected gap in {ident} history")
        with tempfile.TemporaryDirectory() as tmp, wandb.init(entity="sagarck",project="brawl-lab",
                id=ident, group=group, name=name, job_type="analysis",
                resume="allow", config=config, dir=tmp,
                settings=wandb.Settings(disable_git=True, disable_code=True, console="off")) as dest:
            for step,row in pending:
                dest.log({**row, "verified":1}, step=step)
    summary = {k:v for _, row in rows for k,v in row.items()}
    # Resumed runs can expose new history before their summary is updated.
    verify_until = time.monotonic() + 150
    while True:
        cloud = wandb.Api(timeout=30).run(f"{PROJECT}/{ident}")
        actual = {r["_step"]:r for r in cloud.history(samples=1000,pandas=False)}
        have_history = all(step in actual and all(k in actual[step] and math.isclose(v,actual[step][k],rel_tol=1e-8,abs_tol=1e-8)
                           for k,v in row.items()) for step,row in rows)
        have_summary = all(isinstance(cloud.summary.get(k),(int,float)) and math.isclose(v,cloud.summary[k],rel_tol=1e-7,abs_tol=1e-8)
                           for k,v in summary.items())
        if have_history and have_summary and all(cloud.config.get(k)==v for k,v in config.items()):
            print("Verified", cloud.url, "through history step",rows[-1][0],flush=True)
            return
        if time.monotonic() >= verify_until:
            break
        time.sleep(5)
    raise ValueError(f"Incomplete W&B history, summary or configuration in {ident}")


def main():
    evaluation = read(HERE/"evaluation.json")
    bank = read(RUNS/"ppo4096-bank-followup-20261202/audited-review.json")
    sync("bnk4096f","PPO-4096 evaluation on the 700-game bank",{
        "design":"700-game bank", "games_per_policy":700,"setups_per_difficulty":50,
        "endpoint_sha256":evaluation["checkpoint"]["checkpoint_sha256"],
        "bank_sha256":evaluation["bank_sha256"],
        "archived_comparison_sha256":evaluation["existing_comparison_sha256"],
    }, [(0,flatten(bank))])
    root = RUNS/"selfplay-256-20261203"
    pilot = read(HERE/"selfplay.json")
    history = []
    batches = read(root/"audited-rounds.json")
    for batch in batches:
        n = batch["round"]
        history.append((2*n-1,{
            "rollout/round":n,"rollout/accepted_games":8*n,"rollout/actions":batch["actions"],
            "rollout/mean_return":batch["mean_return"],
            "rollout/observation_samples_both_players":batch["combined_observation_samples"],
            "rollout/applied_controls_per_player":batch["applied_controls_per_player"],
        }))
        if "update" in batch:
            update = read(root/f"update-{n:02d}/complete.json")
            history.append((2*n,{
                "update/round":n,"update/trained_games":8*n,"update/step":update["checkpoint_step"],
                "update/optimizer_steps":update["policy_updates"],"update/wall_seconds":update["seconds"],
                "update/post_behavior_kl":update["post_update_behavior_kl"],
                "update/final_gradient_norm":update["history"][-1]["gradient_norm"],
            }))
    rounds = len(pilot["rounds"])
    if len(batches) == rounds and all("update" in batch for batch in batches):
        matches = [
            match for n in range(1, rounds + 1)
            for match in read(root/f"train-{n:02d}/batch-01/diagnostics/rolling/result.json")["matches"]
        ]
        returns = [reward for batch in batches for reward in batch["returns"]]
        if len(returns) != len(matches) or len({(m["setup_id"], m["policy_slot"]) for m in matches}) != len(returns):
            raise ValueError("Final match identities differ from the audited game count")
        outcomes = Counter(m["outcome"] for m in matches)
        final = {
            "games": len(matches), "saved_rounds": rounds,
            "optimizer_steps": sum(b["update"]["policy_updates"] for b in batches),
            "mean_training_return": mean(returns),
            "wins": outcomes["win"], "draws": outcomes["draw"], "losses": outcomes["loss"],
            "match_points": sum(m["match_points"] for m in matches),
            "damage_dealt_per_game": mean(m["damage_dealt"] for m in matches),
            "damage_taken_per_game": mean(m["damage_taken"] for m in matches),
            "net_damage_per_game": mean(m["damage_dealt"] - m["damage_taken"] for m in matches),
            "stock_margin_per_game": mean(m["stocks_taken"] - m["stocks_lost"] for m in matches),
            "applied_controls_per_player": sum(b["applied_controls_per_player"] for b in batches),
            "observation_samples_both_players": sum(b["combined_observation_samples"] for b in batches),
        }
        history.append((2 * rounds + 1, {"training_total/" + k: v for k, v in final.items()}))
    if history:
        sync("sp256aud","Self-play pilot against frozen PPO-4096 · verified rounds",{
            "target_training_games":256, "games_per_round":8, "fixed_opponent":True,
            "initial_sha256":pilot["checkpoint"]["checkpoint_sha256"],
            "initial_optimizer_sha256":pilot["checkpoint"]["optimizer_sha256"],
            "schedule_sha256":hashlib.sha256((HERE/"selfplay.json").read_bytes()).hexdigest(),
        }, history)


if __name__ == "__main__":
    main()
