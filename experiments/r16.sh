#!/bin/zsh
# Round 16, Nov 1 afternoon. Best so far: sft2-att05 (att05's fine-tune on sft2, 15,806 teacher matches) won 61 of 270
# against Hard and above (att05 50 of 270). More teacher data has helped the base slowly (held-out 0.1615 -> 0.1603 ->
# 0.1581) and the fine-tune adds the same on any base, so: at 15:30 pause collection, convert every teacher set (each
# scheduled match once: the sets collected before the resume fix hold replayed copies), then
#   sft3        round 6's recipe on every teacher match, frac 0.25, steps scaled by data (12,500 x N / 7,744)
#   sft3-att05  att05's fine-tune on it (2,000 steps, lr 3e-5, lambda 0.05, outcome-1k twice)
# Collection resumes while they train, pauses for the evaluations (both on schedules 0, 1 and 2: one 90-match
# schedule swings by about 5 points), then resumes until runs/dagger/STOP-collect5.
cd "$(dirname "$0")/.."
source experiments/lib.sh
START=$(date -j -f "%Y-%m-%d %H:%M" "2026-11-01 15:30" +%s)
while (( $(date +%s) < START )); do sleep 60; done
caffeinate -is -w $$ &!
STOP=runs/dagger/STOP-collect5
pause_collect() { touch $STOP; while pgrep -f "out runs/dagger/control-[5-8]k" >/dev/null; do sleep 15; done; }
resume_collect() {  # control-8k on E1-E3, control-7k on E4-E6
  rm -f $STOP
  local spec first set seed
  for spec in 1:control-8k:310 4:control-7k:309; do
    first=${spec%%:*} set=${${spec#*:}%:*} seed=${spec##*:}
    $PY -m brawl_lab.state_arena --reference --prefix E --first $first --instances 3 --as-level 8 \
      --schedule-file runs/dagger/schedule-$seed.json --seed $seed --out runs/dagger/$set --recycle 40 --resume \
      --stop-file $STOP >> runs/dagger/$set.log 2>&1 &
    caffeinate -is -w $! &!
    sleep 10
  done
  say "teacher collection running (control-8k on E1-E3, control-7k on E4-E6)"
}
convert_once() {  # set: convert, keep each scheduled match once, upload
  nice -n 10 $PY -m brawl_lab.state_dagger runs/dagger/$1 --out data/state/dagger/$1 > runs/logs/$1-convert.log 2>&1 \
    && $PY analysis/dedup_manifest.py data/state/dagger/$1 >> runs/logs/$1-convert.log 2>&1 \
    && say "converted $1: $(matches_in $1) matches, $(du -sh data/state/dagger/$1 | cut -f1)" \
    && upload $1 || say "$1 conversion failed"
}
say "pausing teacher collection"
pause_collect
for set in control-5k control-6k control-7k control-8k; do convert_once $set & done
wait
resume_collect
SETS=(); N=0
for set in r1-control control-1k control-2k-b control-3k control-4k control-5k control-6k control-7k control-8k; do
  on_volume $set && { SETS+=(/vol/dagger/$set/manifest.json); N=$(( N + $(matches_in $set) )); } || say "no /dagger/$set; left out"
done
r500() { echo $(( ($1 + 250) / 500 * 500 )); }
S=$(r500 $(( 12500 * N / 7744 )))
CAP=$(( S / 400 + 10 ))
OC1=/vol/dagger/outcome-1k/manifest.json
SFT3=v5-512x8-r16-sft3-$S SA=v5-512x8-r16-sft3-att05
budget_ok $(( CAP + 15 )) || { say "over budget: no round 16"; exit 1; }
say "round 16: $SFT3 on $N teacher matches ($S steps), then $SA"
train $SFT3 /vol/runs/v5-512x8/policy-best.pt 0.25 $S 1000 $CAP "" $SETS
finished $SFT3 || { say "$SFT3 did not finish"; exit 1; }
train $SA /vol/runs/$SFT3/ckpt-$(printf %06d $S).pt 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.05" $SETS $OC1 $OC1
stop_live
$M billing summary | grep -E 'Metered|Credits|Billed'
say "pausing teacher collection for the evaluations"
pause_collect
if finished $SA; then
  evaluate $SA 2000 1 & evaluate $SA 2000 4 1 & wait
  evaluate $SA 2000 1 2 & evaluate $SFT3 $S 4 & wait
else
  say "$SA did not finish"
  evaluate $SFT3 $S 4 & wait
fi
evaluate $SFT3 $S 1 1 & evaluate $SFT3 $S 4 2 & wait
resume_collect
A=runs/arena/native-v5-512x8
p3() { echo $1,$1-seed1,$1-seed2; }
C=(uv run --quiet python analysis/compare_r2.py)
{
  echo "== schedules 0, 1 and 2 pooled"
  $C att05=$(p3 $A-r9-ft2000-att05-s2000) sft2-att05=$(p3 $A-r14-sft2-att05-s2000) sft3=$(p3 $A-r16-sft3-$S-s$S) \
    sft3-att05=$(p3 $A-r16-sft3-att05-s2000)
  echo "\n== schedules 0 and 1 pooled: the bases"
  $C sft2=$A-r14-sft2-25500-s25500,$A-r14-sft2-25500-s25500-seed1 sft3=$A-r16-sft3-$S-s$S,$A-r16-sft3-$S-s$S-seed1
  for seed in 0 1 2; do
    sfx=; (( seed )) && sfx=-seed$seed
    echo "\n== schedule seed $seed"
    $C sft2-att05=$A-r14-sft2-att05-s2000$sfx sft3=$A-r16-sft3-$S-s$S$sfx sft3-att05=$A-r16-sft3-att05-s2000$sfx
  done
  O=(sft2-att05=$A-r14-sft2-att05-s2000 sft3=$A-r16-sft3-$S-s$S sft3-att05=$A-r16-sft3-att05-s2000 teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
} > runs/logs/r16-compare.txt 2>&1
cat runs/logs/r16-compare.txt
say "all done (teacher collection running: touch $STOP to stop)"
