#!/bin/zsh
# Policy v5 size sweep on Modal, kept inside the Starter usage limit ($42.50 this month until the first $10 card charge
# goes through, after which Modal raises it):
#   phase 1: 512x8 and 768x12 in parallel (~$15, usage ends near $32);
#   phase 2: 1024x16 alone (~$20). Its usage passes $40 partway (the $10 charge); if Modal stops it at the limit, it
#   is relaunched every 15 minutes with --resume (train_v5 continues from last.pt, saved every 15 min and 10k steps).
# Runs always pass --resume (cloud/modal_v5.py), so a relaunch never starts over.
#   experiments/v5-sweep.sh [--dry-run] [--phase 2]
cd "$(dirname "$0")/.."
DRY=0; PHASE=1
while [[ $# -gt 0 ]]; do case $1 in --dry-run) DRY=1;; --phase) PHASE=$2; shift;; esac; shift; done
say() { echo "$(date +%H:%M:%S) $*"; }
# one pass = 7,673 h x 225,000 ticks/h x 2 fighters / (128 chunks x 384 scored ticks) = about 70,000 steps
common="--steps 70000 --batch-size 128 --seq 512 --window 128 --chunk 4 --warmup 2000 --eval-every 2000 --ckpt-every 10000 --compile"
typeset -A cfg=([v5-512x8]="--width 512 --layers 8 --lr 4e-4" [v5-768x12]="--width 768 --layers 12 --lr 3e-4"
                [v5-1024x16]="--width 1024 --layers 16 --lr 2e-4")
launch() {  # run in the foreground of this script's background job; returns when the Modal app ends
  say "launch $1: ${cfg[$1]}"
  [[ $DRY == 1 ]] && return 0
  caffeinate -is modal run --detach cloud/modal_v5.py --name $1 --extra "${cfg[$1]} $common" >> runs/logs/modal-$1.log 2>&1
}
finished() { modal volume ls brawl-lab-state /runs/$1 2>/dev/null | grep -q 'metrics.json'; }
apps_running() { modal app list --json 2>/dev/null | python3 -c "import json,sys; print(sum(a['description']=='brawl-lab-v5' and a['state']!='stopped' for a in json.load(sys.stdin)))"; }
tars=$(modal volume ls brawl-lab-state /v3 2>/dev/null | grep -c '\.tar$')
say "shards on the volume: $tars of 40"
[[ $tars -lt 40 && $DRY == 0 ]] && { say "upload not finished"; exit 1; }
if [[ $PHASE == 1 ]]; then
  launch v5-512x8 &
  sleep 20
  launch v5-768x12 &
  wait
  for n in v5-512x8 v5-768x12; do finished $n && say "$n finished" || say "$n did not finish (runs/logs/modal-$n.log)"; done
fi
for attempt in {1..12}; do
  finished v5-1024x16 && break
  if [[ $DRY == 0 && $(apps_running) -gt 0 ]]; then say "a v5 app is still running; waiting"; sleep 900; continue; fi
  say "phase 2, attempt $attempt"
  launch v5-1024x16
  finished v5-1024x16 && break
  [[ $DRY == 1 ]] && break
  say "v5-1024x16 stopped before the end (usage limit?); retrying with --resume in 15 min"
  sleep 900
done
finished v5-1024x16 && say "sweep done" || say "v5-1024x16 not finished after retries"
