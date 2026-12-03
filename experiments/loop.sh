#!/bin/zsh
# Overnight on-policy iteration (the user, Oct 31: hill-climb on performance against the Hard+ bots, standing
# permission within the Modal budget). Each step, for the current model:
#   1. play: lane A its evaluation on schedule seed 0 (90 matches, comparable with every earlier model), lane B 90
#      matches on a fresh schedule (seed 100 + k); both are on-policy data
#   2. label: brawl_lab.state_outcome on those 180 matches -> data/state/dagger/loop-k, uploaded
#   3. train: the next model, a fine-tune of the current one (--outcome-loss attack, lambda 0.05, centred, 2,000 steps,
#      lr 3e-5) on the teacher sets plus every outcome set so far (and the teacher's presses with TW > 0)
# until CUTOFF, runs/logs/STOP-loop, or the budget guard. Then the best two by seed-0 damage margin get a seed-1
# evaluation. Comparison after every step in runs/logs/loop-compare.txt.
# Usage: zsh experiments/loop.sh START_NAME START_STEP TW [OUTCOME_SETS...]
cd "$(dirname "$0")/.."
BUDGET=${BUDGET:-70}
source experiments/lib.sh
caffeinate -is -w $$ &!
CUR=$1 CUR_STEP=$2 TW=$3; shift 3
OCS=(${@:-outcome-1k outcome-2k})
CUTOFF=$(date -j -f "%Y-%m-%d %H:%M" "${LOOP_CUTOFF:-2026-11-01 08:30}" +%s)
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
F="--lr 3e-5 --outcome-loss attack --outcome-weight 0.05 --outcome-center"
(( TW > 0 )) && F="$F --teacher-outcome-weight $TW"
A=runs/arena/native-v5-512x8
out_of() { echo runs/arena/native-$1-s$2; }
MODELS=(r6-f25=$A-r6-f25-16000-s15500 att05=$A-r9-ft2000-att05-s2000)
[[ $CUR == v5-512x8-r9-ft2000-att05 ]] || MODELS+=(${CUR#v5-512x8-}=$(out_of $CUR $CUR_STEP))
k=1
rm -f runs/logs/STOP-loop
say "loop starting from $CUR at step $CUR_STEP, teacher presses weight $TW, outcome sets $OCS"
while (( $(date +%s) < CUTOFF )) && [[ ! -f runs/logs/STOP-loop ]]; do
  # 1. play (the seed-0 evaluation is skipped if it exists: evaluate resumes a finished run at once)
  evaluate $CUR $CUR_STEP 1 &
  P1=$!
  evaluate $CUR $CUR_STEP 4 $((100 + k)) &
  P2=$!
  wait $P1 $P2
  uv run --quiet python analysis/compare_r2.py $MODELS > runs/logs/loop-compare.txt 2>&1
  # 2. label
  set=loop-$k
  $PY -m brawl_lab.state_outcome $(out_of $CUR $CUR_STEP) $(out_of $CUR $CUR_STEP)-seed$((100 + k)) \
    --out data/state/dagger/$set > runs/logs/$set-convert.log 2>&1
  say "$set: $(tail -1 runs/logs/$set-convert.log | cut -c1-160)"
  upload $set && OCS+=($set)
  (( $(date +%s) < CUTOFF )) && [[ ! -f runs/logs/STOP-loop ]] || break
  # 3. train
  NEXT=v5-512x8-loop$k
  budget_ok 15 || { say "budget: stopping the loop"; break; }
  MAN=(); for s in $OCS; do MAN+=(/vol/dagger/$s/manifest.json); done
  train $NEXT /vol/runs/$CUR/ckpt-$(printf %06d $CUR_STEP).pt 0.25 2000 500 15 "$F" $SETS $MAN 2>&1
  finished $NEXT || { say "$NEXT did not finish: stopping the loop"; break; }
  CUR=$NEXT CUR_STEP=2000
  MODELS+=(loop$k=$(out_of $CUR $CUR_STEP))
  k=$((k + 1))
done
stop_live
evaluate $CUR $CUR_STEP 1  # the last model's seed-0 evaluation, if the loop stopped before it
uv run --quiet python analysis/compare_r2.py $MODELS > runs/logs/loop-compare.txt 2>&1
# the two best by damage margin against r6-f25 on seed 0, confirmed on seed 1 (lanes A and B)
BEST=($(python3 - $MODELS <<'EOF'
import json, sys
from pathlib import Path
def rows(d):
    r = json.loads((Path(d) / "report.json").read_text())
    return {(m["seed"], m["level"]): m for m in r["matches"] if "error" not in m and m.get("complete")}
def margin(m):
    return m["damage_dealt"] - m["damage_taken"] if "damage_dealt" in m else 0
specs = [a.split("=", 1) for a in sys.argv[1:]]
base = rows(specs[0][1])
score = {}
for name, d in specs[1:]:
    try:
        r = rows(d)
    except OSError:
        continue
    keys = [k for k in base if k in r]
    score[name] = sum(margin(r[k]) - margin(base[k]) for k in keys) / max(len(keys), 1)
print(" ".join(sorted(score, key=score.get, reverse=True)[:2]))
EOF
))
say "best two on seed 0: $BEST"
lane=1
for b in $BEST; do
  n=v5-512x8-${b}; [[ $b == att05 ]] && n=v5-512x8-r9-ft2000-att05; [[ $b == r6-f25 ]] && n=v5-512x8-r6-f25-16000
  s=2000; [[ $b == r6-f25 ]] && s=15500
  evaluate $n $s $lane 1 &
  lane=4
done
wait
{
  cat runs/logs/loop-compare.txt
  echo "== schedule seed 1"
  S1=(r6-f25=$A-r6-f25-16000-s15500-seed1 att05=$A-r9-ft2000-att05-s2000-seed1)
  for b in $BEST; do [[ $b == att05 || $b == r6-f25 ]] || S1+=($b=$(out_of v5-512x8-$b 2000)-seed1); done
  uv run --quiet python analysis/compare_r2.py $S1
  O=(); for spec in $MODELS; do O+=(${spec%%=*}=${spec#*=}); done
  $PY analysis/attack_outcomes.py ${O[2,-1]} teacher=runs/dagger/control-4k --max 300
  $PY analysis/defense_analysis.py ${O[2,-1]} teacher=runs/dagger/control-4k --max 300
} > runs/logs/loop-final.txt 2>&1
$M billing summary | grep -E 'Metered|Credits|Billed'
say "all done"
