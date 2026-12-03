#!/bin/zsh
# Round 9, Oct 31 evening (standing permission to hill-climb within the Modal budget). Round 8's outcome labels as
# cross-entropy targets (good presses as played, bad ones relabelled to keep holding) made the model passive, not
# choosier: oc20 answered 27% of close attacks (r6-f25 36%), changed inputs 6.9 times a second (7.9), and won 3 of 90,
# with its attack outcomes about as before (lands first 25%, hit first 22%). Here the labelled presses get
# train_v5 --outcome-loss attack instead: a policy-gradient step on starting an attack or not, -A log p(start), A = +1
# good, -1 bad, which says nothing about what to do instead. Fine-tunes of round 6's best (r6-f25 at step 15,500) for
# 2,000 steps at lr 3e-5, same data plus outcome-1k twice; a control without the outcome data; two strengths.
# Arena one at a time on E1-E3, after round 8's evaluations (E4-E6 collect teacher data).
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
OC=/vol/dagger/outcome-1k/manifest.json
INIT=/vol/runs/v5-512x8-r6-f25-16000/ckpt-015500.pt
CTL=v5-512x8-r9-ft2000-ctl A01=v5-512x8-r9-ft2000-att01 A05=v5-512x8-r9-ft2000-att05
if budget_ok $(( 3 * 15 )); then
  say "round 9 starting: $CTL, $A01, $A05"
  train $CTL $INIT 0.25 2000 500 15 "--lr 3e-5" $SETS &
  sleep 20
  train $A01 $INIT 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.01" $SETS $OC $OC &
  sleep 20
  train $A05 $INIT 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.05" $SETS $OC $OC &
  wait
  sleep 15; stop_live
else
  say "over budget: no round 9"; exit 1
fi
while pgrep -f "zsh experiments/r8b.sh" >/dev/null; do sleep 30; done
EVALS=(baseline=runs/arena/native-v5-512x8 r6-f25@15500=runs/arena/native-v5-512x8-r6-f25-16000-s15500)
OTHER=(r6f25=runs/arena/native-v5-512x8-r6-f25-16000-s15500)
for name in $CTL $A01 $A05; do
  finished $name || { say "$name did not finish; no eval"; continue; }
  evaluate $name 2000 1
  EVALS+=(${name##*-}@2000=runs/arena/native-$name-s2000)
  OTHER+=(${name##*-}=runs/arena/native-$name-s2000)
done
$M billing summary | grep -E 'Metered|Credits|Billed'
{
  uv run --quiet python analysis/compare_r2.py $EVALS
  $PY analysis/attack_outcomes.py $OTHER teacher=runs/dagger/control-4k --max 300
  $PY analysis/hit_context.py $OTHER teacher=runs/dagger/control-4k --max 300
  $PY analysis/defense_analysis.py $OTHER teacher=runs/dagger/control-4k --max 300
} > runs/logs/r9-compare.txt 2>&1
cat runs/logs/r9-compare.txt
say "all done"
