#!/bin/zsh
# Round 14, Nov 1 morning. Round 13: att05's fine-tune adds a steady gain on any base (on r12-sft: damage margin +36
# and +65, stocks +0.12 and +0.22 on seeds 0 and 1), but r12-sft itself (12,016 teacher matches, 16,000 steps) was
# no better than r6-f25 in the arena, so sft-att05 ~ att05 (best: 17% of 180). Teacher data collected overnight on
# all six copies; at 06:00: stop, convert, upload, then
#   sft2        round 6's recipe on every teacher match, frac 0.25, steps scaled by data (12,500 x N / 7,744, as 5b)
#   sft2-att05  att05's fine-tune on it (2,000 steps, lr 3e-5, lambda 0.05, outcome-1k twice)
# both evaluated on seeds 0 and 1.
cd "$(dirname "$0")/.."
source experiments/lib.sh
START=$(date -j -f "%Y-%m-%d %H:%M" "2026-11-01 06:00" +%s)
while (( $(date +%s) < START )); do sleep 60; done
caffeinate -is -w $$ &!
say "stopping teacher collection"
touch runs/dagger/STOP-collect4
while pgrep -f "out runs/dagger/control-[56]k" >/dev/null; do sleep 15; done
say "collected: control-5k $(collected control-5k), control-6k $(collected control-6k)"
convert control-5k runs/dagger/control-5k
convert control-6k runs/dagger/control-6k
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
