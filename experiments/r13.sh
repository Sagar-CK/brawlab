#!/bin/zsh
# Round 13, Nov 1 night. Round 12: the attack loss through a whole run is too strong (full-att05 4 of 90, full-att02
# 9 and 11 of 90), and att05's fine-tune with outcome-2k, centring and no recovery presses won 10 of 90 on seed 0
# (att05 17); nothing beats att05's plain recipe yet. r12-sft (round 6's recipe plus control-5k, 12,016 teacher
# matches) has the lowest held-out loss so far (0.1603). Stack the two: att05's exact fine-tune (2,000 steps, lr 3e-5,
# lambda 0.05, outcome-1k twice, no centring) on r12-sft. Evaluated on seeds 0 and 1 once round 12's queue is done
# (teacher collection pauses for it, then resumes).
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
SETS5=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k,control-5k}/manifest.json)
OC1=/vol/dagger/outcome-1k/manifest.json
SA=v5-512x8-r13-sft-att05
if budget_ok 15; then
  train $SA /vol/runs/v5-512x8-r12-sft/ckpt-016000.pt 0.25 2000 500 15 \
    "--lr 3e-5 --outcome-loss attack --outcome-weight 0.05" $SETS5 $OC1 $OC1
  stop_live
else
  say "over budget: no round 13"; exit 1
fi
while pgrep -f "zsh experiments/r12.sh" >/dev/null; do sleep 30; done
say "round 12 done; pausing teacher collection"
touch runs/dagger/STOP-collect4
while pgrep -f "out runs/dagger/control-[56]k" >/dev/null; do sleep 15; done
finished $SA && { evaluate $SA 2000 1 & evaluate $SA 2000 4 1 & wait; }
say "resuming teacher collection"
rm -f runs/dagger/STOP-collect4
$PY -m brawl_lab.state_arena --reference --prefix E --first 4 --instances 3 --as-level 8 \
  --schedule-file runs/dagger/schedule-307.json --seed 307 --out runs/dagger/control-5k --recycle 40 --resume \
  --stop-file runs/dagger/STOP-collect4 >> runs/dagger/control-5k.log 2>&1 &
caffeinate -is -w $! &!
sleep 10
$PY -m brawl_lab.state_arena --reference --prefix E --first 1 --instances 3 --as-level 8 \
  --schedule-file runs/dagger/schedule-308.json --seed 308 --out runs/dagger/control-6k --recycle 40 --resume \
  --stop-file runs/dagger/STOP-collect4 >> runs/dagger/control-6k.log 2>&1 &
caffeinate -is -w $! &!
A=runs/arena/native-v5-512x8
{
  for seed in 0 1; do
    sfx=; (( seed )) && sfx=-seed1
    echo "== schedule seed $seed"
    uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500$sfx att05=$A-r9-ft2000-att05-s2000$sfx \
      sft=$A-r12-sft-s16000$sfx sft-att05=$A-r13-sft-att05-s2000$sfx
  done
  O=(r6f25=$A-r6-f25-16000-s15500 att05=$A-r9-ft2000-att05-s2000 sft=$A-r12-sft-s16000 sft-att05=$A-r13-sft-att05-s2000
     teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
} > runs/logs/r13-compare.txt 2>&1
cat runs/logs/r13-compare.txt
say "all done (teacher collection running: touch runs/dagger/STOP-collect4 to stop)"
