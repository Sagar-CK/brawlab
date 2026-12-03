#!/bin/zsh
# After the CPU evals: measure collection speed at 8, 11 and 14 lighter copies (20 min each), then collect overnight
# with the fastest count until 09:00.
cd "$(dirname "$0")/../data/game-mod"
say() { echo "$(date +%H:%M:%S) $*"; }
collected() { tail -50 collector-logs/overnight.log | grep -o "collected=[0-9.]*" | tail -1 | cut -d= -f2; }
until grep -q "all evals done" ../../runs/logs/eval-queue-v4.out 2>/dev/null; do sleep 60; done
say "evals done; starting the scale test"
best=8; best_rate=0
for n in 8 11 14; do
  pkill -f "scripts/overnight[.]py"; sleep 2
  nohup caffeinate -is python3 scripts/overnight.py --target $n --max-instances $n --min-instances $n --until 23:59 --matches-per-run 40 --swap-low-mb 9500 --swap-high-mb 14000 >> collector-logs/overnight-scale.out 2>&1 &
  sleep 300   # let the copies start and settle
  a=$(collected); t0=$(date +%s); sleep 900; b=$(collected); t1=$(date +%s)
  rate=$(python3 -c "print(round(($b - $a) / (($t1 - $t0) / 3600), 1))")
  mem=$(memory_pressure | tail -1 | grep -o "[0-9]*%"); swap=$(sysctl -n vm.swapusage | awk '{print $6}')
  say "$n copies: $rate game-hours per hour (memory free $mem, swap $swap)"
  if python3 -c "import sys; sys.exit(0 if $rate > $best_rate * 1.03 else 1)"; then best=$n; best_rate=$rate; fi
done
pkill -f "scripts/overnight[.]py"; sleep 2
nohup caffeinate -is python3 scripts/overnight.py --target $best --max-instances $best --min-instances 2 --until 09:00 --matches-per-run 40 --swap-low-mb 9500 --swap-high-mb 14000 >> collector-logs/overnight-scale.out 2>&1 &
say "collecting overnight with $best copies (best rate $best_rate game-hours per hour)"
