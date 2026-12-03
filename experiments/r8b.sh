#!/bin/zsh
# Round 8, continued: the laptop lost its network at 16:35 (DNS), the Modal clients exited and both runs stopped at
# about step 7,500 of 16,000; r8.sh then found no checkpoints. Same runs, same settings: train_v5 --resume continues
# from last.pt. The rest as r8.sh (see there), with experiments/lib.sh's network-proof train().
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
OC=/vol/dagger/outcome-1k/manifest.json
A20=v5-512x8-r8-f25-16000-oc20 A60=v5-512x8-r8-f25-16000-oc60
if budget_ok $(( 30 + 30 )); then
  say "round 8 resuming: $A20, $A60"
  train $A20 /vol/runs/v5-512x8/policy-best.pt 0.25 16000 500 30 "--outcome-weight 20" $SETS $OC $OC &
  sleep 20
  train $A60 /vol/runs/v5-512x8/policy-best.pt 0.25 16000 500 30 "--outcome-weight 60" $SETS $OC $OC &
  wait
  sleep 15; stop_live
else
  say "over budget: no round 8"; exit 1
fi
EVALS=(baseline=runs/arena/native-v5-512x8 c1k-2000=runs/arena/native-v5-512x8-c1k-2000
       r6-f25@15500=runs/arena/native-v5-512x8-r6-f25-16000-s15500)
OTHER=(r6f25=runs/arena/native-v5-512x8-r6-f25-16000-s15500)
for name in $A20 $A60; do
  finished $name || { say "$name did not finish; no eval"; continue; }
  evaluate $name 16000 1  # the end of the run: held-out loss measures imitation of the teacher, not what these change
  EVALS+=(${name##*-}@16000=runs/arena/native-$name-s16000)
  OTHER+=(${name##*-}=runs/arena/native-$name-s16000)
done
$M billing summary | grep -E 'Metered|Credits|Billed'
{
  uv run --quiet python analysis/compare_r2.py $EVALS
  $PY analysis/attack_outcomes.py $OTHER teacher=runs/dagger/control-4k --max 300
  $PY analysis/hit_context.py $OTHER teacher=runs/dagger/control-4k --max 300
  $PY analysis/defense_analysis.py $OTHER teacher=runs/dagger/control-4k --max 300
} > runs/logs/r8-compare.txt 2>&1
cat runs/logs/r8-compare.txt
say "all done"
