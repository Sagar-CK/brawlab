#!/bin/zsh
# Round 14, restarted 06:40: r14.sh's sets had 2,883 duplicate matches (resumed collections replayed matches that the
# evaluations in between had moved out of the copies' folders: brawl_lab.state_arena --resume only looked there),
# so its sft2 run was stopped after 2 minutes; control-5k and control-6k's manifests now list each match once
# (15,806 teacher matches in all). Everything else as r14.sh, from its training on.
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
SETS=(); N=0
for set in r1-control control-1k control-2k-b control-3k control-4k control-5k control-6k; do
  on_volume $set && { SETS+=(/vol/dagger/$set/manifest.json); N=$(( N + $(matches_in $set) )); } || say "no /dagger/$set; left out"
done
r500() { echo $(( ($1 + 250) / 500 * 500 )); }
S=$(r500 $(( 12500 * N / 7744 )))
CAP=$(( S / 400 + 10 ))
OC1=/vol/dagger/outcome-1k/manifest.json
SFT2=v5-512x8-r14-sft2-$S SA=v5-512x8-r14-sft2-att05
budget_ok $(( CAP + 15 )) || { say "over budget: no round 14"; exit 1; }
say "round 14: $SFT2 on $N teacher matches ($S steps), then $SA"
train $SFT2 /vol/runs/v5-512x8/policy-best.pt 0.25 $S 1000 $CAP "" $SETS
finished $SFT2 || { say "$SFT2 did not finish"; exit 1; }
train $SA /vol/runs/$SFT2/ckpt-$(printf %06d $S).pt 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.05" $SETS $OC1 $OC1
stop_live
$M billing summary | grep -E 'Metered|Credits|Billed'
evaluate $SFT2 $S 1 &
evaluate $SFT2 $S 4 1 &
wait
finished $SA && { evaluate $SA 2000 1 & evaluate $SA 2000 4 1 & wait; }
A=runs/arena/native-v5-512x8
{
  for seed in 0 1; do
    sfx=; (( seed )) && sfx=-seed1
    echo "== schedule seed $seed"
    uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500$sfx att05=$A-r9-ft2000-att05-s2000$sfx \
      sft=$A-r12-sft-s16000$sfx sft-att05=$A-r13-sft-att05-s2000$sfx sft2=$A-r14-sft2-$S-s$S$sfx sft2-att05=$A-r14-sft2-att05-s2000$sfx
  done
  O=(r6f25=$A-r6-f25-16000-s15500 att05=$A-r9-ft2000-att05-s2000 sft2=$A-r14-sft2-$S-s$S sft2-att05=$A-r14-sft2-att05-s2000
     teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
} > runs/logs/r14-compare.txt 2>&1
cat runs/logs/r14-compare.txt
say "all done"
