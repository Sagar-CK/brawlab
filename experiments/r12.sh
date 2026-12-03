#!/bin/zsh
# Round 12, Oct 31 night. Round 11 (stacking more attack-loss fine-tunes on att05, adding the teacher's own presses)
# improved attack outcomes (lands first 32-33%, AUC up to 0.75) but not results: stocks taken -0.10 to -0.27 against
# att05, self-destructs rising (0.08 r6-f25, 0.16 att05, 0.27 both) and fewer Heavy presses. An airborne Heavy is a
# recovery (or ground pound), not an attack, so --outcome-skip-recovery leaves those presses out of attack_loss and
# counts only Light starts in the air. Runs:
#   sft         round 6's recipe from the base (frac 0.25, 16,000 steps) plus control-5k: 12,016 teacher matches
#   full-att02  the same with the attack loss all the way (lambda 0.02), outcome-1k x2 + outcome-2k, centred, no recovery
#   full-att05  lambda 0.05
#   ft-noair    att05's fine-tune (r6-f25, 2,000 steps, lr 3e-5, lambda 0.05) plus outcome-2k, centred, no recovery
# Teacher collection on all six copies while they train (control-5k resumed on E4-E6, control-6k on E1-E3), then the
# evaluations (seed 0, then seed 1), then collection again until 07:00.
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
collect() {  # until runs/dagger/STOP-collect4
  rm -f runs/dagger/STOP-collect4
  $PY -m brawl_lab.state_arena --reference --prefix E --first 4 --instances 3 --as-level 8 \
    --schedule-file runs/dagger/schedule-307.json --seed 307 --out runs/dagger/control-5k --recycle 40 --resume \
    --stop-file runs/dagger/STOP-collect4 >> runs/dagger/control-5k.log 2>&1 &
  sleep 10
  $PY -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 3 --as-level 8 \
    --schedule-file runs/dagger/schedule-308.json --seed 308 --out runs/dagger/control-6k --recycle 40 \
    $([[ -d runs/dagger/control-6k ]] && echo --resume) --stop-file runs/dagger/STOP-collect4 >> runs/dagger/control-6k.log 2>&1 &
  caffeinate -is -w $! &!  # keeps the Mac awake while collecting, also after this script ends
}
stop_collect() { touch runs/dagger/STOP-collect4; while pgrep -f "out runs/dagger/control-[56]k" >/dev/null; do sleep 15; done; }
collect
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
SETS5=($SETS /vol/dagger/control-5k/manifest.json)
OC1=/vol/dagger/outcome-1k/manifest.json OC2=/vol/dagger/outcome-2k/manifest.json
BASE=/vol/runs/v5-512x8/policy-best.pt R6=/vol/runs/v5-512x8-r6-f25-16000/ckpt-015500.pt
G="--outcome-loss attack --outcome-center --outcome-skip-recovery"
SFT=v5-512x8-r12-sft FA2=v5-512x8-r12-full-att02 FA5=v5-512x8-r12-full-att05 FTN=v5-512x8-r12-ft-noair
if budget_ok $(( 3 * 48 + 15 )); then
  say "round 12 starting: $SFT, $FA2, $FA5, $FTN"
  train $SFT $BASE 0.25 16000 500 48 "" $SETS5 &
  T1=$!; sleep 20
  train $FA2 $BASE 0.25 16000 500 48 "$G --outcome-weight 0.02" $SETS5 $OC1 $OC1 $OC2 &
  T2=$!; sleep 20
  train $FA5 $BASE 0.25 16000 500 48 "$G --outcome-weight 0.05" $SETS5 $OC1 $OC1 $OC2 &
  T3=$!; sleep 20
  train $FTN $R6 0.25 2000 500 15 "--lr 3e-5 $G --outcome-weight 0.05" $SETS $OC1 $OC1 $OC2 &
  T4=$!
  wait $T1 $T2 $T3 $T4
  sleep 15; stop_live
else
  say "over budget: no round 12"; exit 1
fi
$M billing summary | grep -E 'Metered|Credits|Billed'
stop_collect
say "collection paused: control-5k $(collected control-5k), control-6k $(collected control-6k)"
for n in $SFT $FA2 $FA5 $FTN; do s=16000; [[ $n == $FTN ]] && s=2000; fetch $n $s >/dev/null; done
nice -n 15 $PY analysis/attack_auc.py runs/modal/v5-512x8-r9-ft2000-att05/ckpt-002000.pt \
  runs/modal/{$SFT,$FA2,$FA5}/ckpt-016000.pt runs/modal/$FTN/ckpt-002000.pt > runs/logs/r12-auc.txt 2>&1 &
lane_a() { finished $FA2 && evaluate $FA2 16000 1; finished $FA2 && evaluate $FA2 16000 1 1; finished $SFT && evaluate $SFT 16000 1 1; }
lane_b() { finished $FA5 && evaluate $FA5 16000 4; finished $FTN && evaluate $FTN 2000 4; finished $SFT && evaluate $SFT 16000 4; }
lane_a &
lane_b &
wait
finished $FA5 && evaluate $FA5 16000 1 1 &
finished $FTN && evaluate $FTN 2000 4 1 &
wait
collect
A=runs/arena/native-v5-512x8
{
  for seed in 0 1; do
    sfx=; (( seed )) && sfx=-seed1
    echo "== schedule seed $seed"
    uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500$sfx att05=$A-r9-ft2000-att05-s2000$sfx \
      sft=$A-r12-sft-s16000$sfx full-att02=$A-r12-full-att02-s16000$sfx full-att05=$A-r12-full-att05-s16000$sfx \
      ft-noair=$A-r12-ft-noair-s2000$sfx
  done
  O=(att05=$A-r9-ft2000-att05-s2000 sft=$A-r12-sft-s16000 full-att02=$A-r12-full-att02-s16000
     full-att05=$A-r12-full-att05-s16000 ft-noair=$A-r12-ft-noair-s2000 teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
  cat runs/logs/r12-auc.txt
} > runs/logs/r12-compare.txt 2>&1
cat runs/logs/r12-compare.txt
say "all done (teacher collection running until stopped: touch runs/dagger/STOP-collect4)"
