#!/bin/zsh
# Round 11, Oct 31 night. Round 10: lambda 0.05 for 2,000 steps is best (att05: 19% of 90 on schedule seed 0, 16% on
# seed 1; against r6-f25 over 180 paired matches about +63 damage margin and +0.28 stocks); 0.1 and 0.2 drift from
# the teacher and win less, 4,000 steps adds nothing. What's left: lands first 30% (the teacher 37%), and punished
# dodges (1.2 openings a minute after its own dodge, the teacher 0.6). Three fine-tunes at lambda 0.05, 2,000 steps,
# lr 3e-5, advantages centred per source (--outcome-center; newer policies land more than they're punished):
#   iter   from att05, outcome-1k + outcome-2k (about 900 new policy matches: rounds 8-10's evaluations)
#   teach  from r6-f25, outcome-1k + the teacher's own presses (--teacher-outcome-weight 0.3, about the policy's total)
#   both   from att05, outcome-1k + outcome-2k + the teacher's presses
# Arena: two lanes; November budget guard 70 until the $30 credit shows (it applies against usage).
cd "$(dirname "$0")/.."
BUDGET=70
source experiments/lib.sh
caffeinate -is -w $$ &!
A=runs/arena/native-v5-512x8
NEW=($A-r8-f25-16000-oc20-s16000 $A-r8-f25-16000-oc60-s16000 $A-r9-ft2000-{ctl,att01,att05}-s2000
     $A-r9-ft2000-att05-s2000-seed1 $A-r10-ft2000-{att10,att20}-s2000 $A-r10-ft4000-att05-s4000 $A-r6-f25-16000-s15500-seed1)
$PY -m brawl_lab.state_outcome $NEW --out data/state/dagger/outcome-2k > runs/logs/outcome-2k-convert.log 2>&1
say "outcome-2k: $(tail -1 runs/logs/outcome-2k-convert.log)"
upload outcome-2k || exit 1
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
OC1=/vol/dagger/outcome-1k/manifest.json OC2=/vol/dagger/outcome-2k/manifest.json
R6=/vol/runs/v5-512x8-r6-f25-16000/ckpt-015500.pt ATT05=/vol/runs/v5-512x8-r9-ft2000-att05/ckpt-002000.pt
F="--lr 3e-5 --outcome-loss attack --outcome-weight 0.05 --outcome-center"
IT=v5-512x8-r11-iter TE=v5-512x8-r11-teach BO=v5-512x8-r11-both
if budget_ok $(( 3 * 15 )); then
  say "round 11 starting: $IT, $TE, $BO"
  train $IT $ATT05 0.25 2000 500 15 "$F" $SETS $OC1 $OC2 &
  T1=$!; sleep 20
  train $TE $R6 0.25 2000 500 15 "$F --teacher-outcome-weight 0.3" $SETS $OC1 $OC1 &
  T2=$!; sleep 20
  train $BO $ATT05 0.25 2000 500 15 "$F --teacher-outcome-weight 0.3" $SETS $OC1 $OC2 &
  T3=$!
  wait $T1 $T2 $T3
  sleep 15; stop_live
else
  say "over budget: no round 11"; exit 1
fi
$M billing summary | grep -E 'Metered|Credits|Billed'
for n in $IT $TE $BO; do fetch $n 2000 >/dev/null; done
nice -n 15 $PY analysis/attack_auc.py runs/modal/v5-512x8-r9-ft2000-att05/ckpt-002000.pt runs/modal/{$IT,$TE,$BO}/ckpt-002000.pt \
  > runs/logs/r11-auc.txt 2>&1 &
lane_a() { finished $IT && evaluate $IT 2000 1; finished $BO && evaluate $BO 2000 1; }
lane_b() { finished $TE && evaluate $TE 2000 4; finished $IT && evaluate $IT 2000 4 1; }
lane_a &
lane_b &
wait
finished $BO && evaluate $BO 2000 1 1  # both on schedule seed 1, once the lanes are free
{
  echo "== schedule seed 0"
  uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500 att05=$A-r9-ft2000-att05-s2000 \
    iter=$A-r11-iter-s2000 teach=$A-r11-teach-s2000 both=$A-r11-both-s2000
  echo "== schedule seed 1"
  uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500-seed1 att05=$A-r9-ft2000-att05-s2000-seed1 \
    iter=$A-r11-iter-s2000-seed1 both=$A-r11-both-s2000-seed1
  O=(att05=$A-r9-ft2000-att05-s2000 iter=$A-r11-iter-s2000 teach=$A-r11-teach-s2000 both=$A-r11-both-s2000
     teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
  cat runs/logs/r11-auc.txt
} > runs/logs/r11-compare.txt 2>&1
cat runs/logs/r11-compare.txt
say "all done"
