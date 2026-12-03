#!/bin/zsh
# Continues curve-v2 without the change-weighted run: waits for the full 451 h run (pid in $1) to finish,
# then 128/32/8/2 h with the same settings, logged to W&B group curve-v2.
cd "$(dirname "$0")/.."
while kill -0 $1 2>/dev/null; do sleep 30; done
for h in 128 32 8 2; do
  uv run python -m brawl_lab.state_policy --packed data/packed/v1 --out runs/state-policy-v2-${h}h --steps 20000 --eval-every 1000 \
    --val-windows 32768 --wandb-project brawl-lab --wandb-group curve-v2 --train-hours $h \
    > runs/logs/state-policy-v2-${h}h.log 2>&1
done
echo done > runs/logs/curve-v2.done
