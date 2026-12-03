#!/bin/zsh
# Every 5 minutes: Modal spend since the start, pipeline stage, each run's progress, errors. Stops every brawl-lab app
# if this session's spend passes $40 (the user's hard cap is $50).
cd "$(dirname "$0")/.."
BASE=0.43; LIMIT=40
while true; do
  spend=$(modal billing summary --json 2>/dev/null | python3 -c "import sys,json; print(round(float(json.load(sys.stdin)['metered_cost']) - $BASE, 2))" 2>/dev/null || echo "?")
  apps=$(modal app list --json 2>/dev/null | python3 -c "
import sys, json
a = [x for x in json.load(sys.stdin) if x['description'] == 'brawl-lab-train' and x['state'] not in ('stopped',)]
print(len(a), ' '.join(x['app_id'] for x in a))" 2>/dev/null || echo "? ")
  stage=$(tail -1 runs/logs/modal-sweep.out 2>/dev/null)
  runs=""
  for f in runs/logs/modal-sweep-v3-*.log(N); do
    n=${f:t:r}; n=${n#modal-sweep-v3-}
    last=$(grep -o '{"loss".*}' $f | tail -1 | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); print(f\"step {d['step']} val {d['loss']:.4f}\")" 2>/dev/null)
    err=$(grep -m1 -E "Traceback|CUDA out of memory|Error:|error:" $f | cut -c1-120)
    runs="$runs | $n: ${last:-starting}${err:+ ERROR: $err}"
  done
  echo "$(date +%H:%M) spend \$$spend | running apps ${apps%% *} | $stage$runs"
  if [[ "$spend" != "?" ]] && (( $(echo "$spend > $LIMIT" | bc -l) )); then
    for id in ${=apps#* }; do modal app stop --yes $id >/dev/null 2>&1; done
    echo "BUDGET STOP: spend \$$spend passed \$$LIMIT; stopped all brawl-lab apps"; break
  fi
  if [ -f runs/logs/modal-sweep.out ] && grep -q "ERROR" runs/logs/modal-sweep.out; then echo "pipeline error: $(grep ERROR runs/logs/modal-sweep.out | tail -1)"; fi
  done_runs=$(grep -l '"step": 50000' runs/logs/modal-sweep-v3-*.log(N) 2>/dev/null | wc -l | tr -d ' ')
  [ "$done_runs" = "4" ] && { echo "all four sweep runs finished"; break; }
  sleep 300
done
