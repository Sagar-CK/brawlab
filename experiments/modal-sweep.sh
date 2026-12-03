#!/bin/zsh
# Upload → pack inputs v3 on Modal (CPU) → four H100 training runs (detached, so they survive the Mac sleeping).
cd "$(dirname "$0")/.."
say() { echo "$(date +%H:%M:%S) $*"; }
say "waiting for the upload"
while pgrep -f "modal volume put brawl-lab-state data/state/collector " >/dev/null; do sleep 20; done
n=$(modal volume ls brawl-lab-state /collector 2>/dev/null | grep -c "\.npz")
say "upload finished: $n match files on the volume"
[ "$n" -lt 6553 ] && { say "ERROR: expected 6553 files"; exit 1; }
say "packing v3"
modal run cloud/modal_train.py --action pack --packed v3 > runs/logs/modal-pack-v3.log 2>&1 || { say "ERROR: pack failed (runs/logs/modal-pack-v3.log)"; exit 1; }
say "pack done: $(grep -o '{"rows".*}' runs/logs/modal-pack-v3.log)"
for cfg in "256 4 3e-4 500" "384 6 3e-4 500" "512 8 2e-4 1000" "768 12 1.5e-4 1000"; do
  set -- ${=cfg}
  name=sweep-v3-${1}x${2}
  nohup modal run --detach cloud/modal_train.py --name $name --packed v3 --extra "--steps 50000 --eval-every 1000 --ckpt-every 5000 --val-windows 32768 --width $1 --layers $2 --lr $3 --warmup $4 --wandb-group sweep-v3" > runs/logs/modal-$name.log 2>&1 &
  sleep 5
done
say "sweep launched"
