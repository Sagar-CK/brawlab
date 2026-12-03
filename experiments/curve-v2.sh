#!/bin/zsh
# State policy, logged to W&B (brawl-lab, group curve-v2). Same model and 20k-step budget for every run:
# all 451 h, all 451 h with change ticks weighted 5x, then 128/32/8/2 h for the learning curve.
cd "$(dirname "$0")/.."
run() {
  name=$1; shift
  uv run python -m brawl_lab.state_policy --packed data/packed/v1 --out runs/$name --steps 20000 --eval-every 1000 \
    --val-windows 32768 --wandb-project brawl-lab --wandb-group curve-v2 "$@" > runs/logs/$name.log 2>&1
}
run state-policy-v2-451h
run state-policy-v2-451h-cw5 --change-weight 5
for h in 128 32 8 2; do run state-policy-v2-${h}h --train-hours $h; done
echo done > runs/logs/curve-v2.done
