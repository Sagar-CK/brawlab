#!/bin/zsh
# Round 15, Nov 1 morning. Round 14: att05's fine-tune on sft2 (15,806 teacher matches, held-out 0.1581) won 39 of
# 180 (att05 31); the fine-tune adds about +60 damage margin and +0.2-0.3 stocks on every base so far. The gap left
# is offence: about 10 attacks a minute land first (the teacher 14), and 53% of presses neither land nor get hit
# (the teacher 47%), which attack_loss ignores. Two fine-tunes of sft2 (2,000 steps, lr 3e-5, lambda 0.05,
# outcome-1k twice), one change each against sft2-att05:
#   sc   + --outcome-center --outcome-skip-recovery (recoveries are mostly "neither" presses)
#   scn  + --outcome-neutral -0.3: neither-presses count as mildly bad, so attacks move to moments where they land
# Evaluated on seeds 0 and 1 after r15-eval.sh (att05 and sft2-att05 on seed 2); then teacher collection resumes.
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k,control-5k,control-6k}/manifest.json)
OC1=/vol/dagger/outcome-1k/manifest.json
INIT=/vol/runs/v5-512x8-r14-sft2-25500/ckpt-025500.pt
F="--lr 3e-5 --outcome-loss attack --outcome-weight 0.05 --outcome-center --outcome-skip-recovery"
SC=v5-512x8-r15-sc SCN=v5-512x8-r15-scn
budget_ok 30 || { say "over budget"; exit 1; }
train $SC $INIT 0.25 2000 500 15 "$F" $SETS $OC1 $OC1 &
T1=$!; sleep 20
train $SCN $INIT 0.25 2000 500 15 "$F --outcome-neutral -0.3" $SETS $OC1 $OC1 &
T2=$!
wait $T1 $T2
stop_live
while pgrep -f "zsh experiments/r15-eval.sh" >/dev/null; do sleep 30; done
finished $SC && evaluate $SC 2000 1 &
finished $SCN && evaluate $SCN 2000 4 &
wait
finished $SC && evaluate $SC 2000 1 1 &
finished $SCN && evaluate $SCN 2000 4 1 &
wait
$M billing summary | grep -E 'Metered|Credits|Billed'
A=runs/arena/native-v5-512x8
{
  for seed in 0 1; do
    sfx=; (( seed )) && sfx=-seed1
    echo "== schedule seed $seed"
    uv run --quiet python analysis/compare_r2.py att05=$A-r9-ft2000-att05-s2000$sfx sft2=$A-r14-sft2-25500-s25500$sfx \
      sft2-att05=$A-r14-sft2-att05-s2000$sfx sc=$A-r15-sc-s2000$sfx scn=$A-r15-scn-s2000$sfx
  done
  O=(sft2-att05=$A-r14-sft2-att05-s2000 sc=$A-r15-sc-s2000 scn=$A-r15-scn-s2000 teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
} > runs/logs/r15-compare.txt 2>&1
cat runs/logs/r15-compare.txt
say "all done"
