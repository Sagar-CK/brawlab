#!/bin/zsh
# Round 10, Oct 31 evening. Round 9's attack loss worked: fine-tunes of r6-f25 with --outcome-loss attack cut the
# share of attacks hit first from 23% to 17% (lambda 0.01) and 16% (0.05, the teacher's rate) and won 16% and 19% of
# 90 (r6-f25 13%, the fine-tuning control 9%); att05 against the control: damage margin +99 (se 21), stocks +0.44
# (se 0.11). The stronger one was better, so: lambda 0.1 and 0.2 (2,000 steps) and 0.05 for 4,000 steps, all from
# r6-f25. Two arena lanes (teacher collection on E4-E6 stops): E1-E3 att10 then att05-4k; E4-E6 att05 on schedule
# seed 1, att20, then r6-f25 on seed 1 (180 paired matches for the two; att05's seed-1 matches are also on-policy
# data for round 11).
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
touch runs/dagger/STOP-collect3
while pgrep -f "out runs/dagger/control-5k" >/dev/null; do sleep 15; done
say "teacher collection stopped: control-5k $(collected control-5k) matches"
SETS=(/vol/dagger/{r1-control,control-1k,control-2k-b,control-3k,control-4k}/manifest.json)
OC=/vol/dagger/outcome-1k/manifest.json
INIT=/vol/runs/v5-512x8-r6-f25-16000/ckpt-015500.pt
A10=v5-512x8-r10-ft2000-att10 A20=v5-512x8-r10-ft2000-att20 L05=v5-512x8-r10-ft4000-att05
evaluate v5-512x8-r9-ft2000-att05 2000 4 1 &  # lane B starts while round 10 trains
LANE_B=$!
if budget_ok $(( 15 + 15 + 20 )); then
  say "round 10 starting: $A10, $A20, $L05"
  train $A10 $INIT 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.1" $SETS $OC $OC &
  T1=$!; sleep 20
  train $A20 $INIT 0.25 2000 500 15 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.2" $SETS $OC $OC &
  T2=$!; sleep 20
  train $L05 $INIT 0.25 4000 500 20 "--lr 3e-5 --outcome-loss attack --outcome-weight 0.05" $SETS $OC $OC &
  T3=$!
  wait $T1 $T2 $T3
else
  say "over budget: no round 10"; exit 1
fi
lane_a() { finished $A10 && evaluate $A10 2000 1; finished $L05 && evaluate $L05 4000 1; }
lane_b() { wait $LANE_B 2>/dev/null; finished $A20 && evaluate $A20 2000 4; evaluate v5-512x8-r6-f25-16000 15500 4 1; }
lane_a &
lane_b &
wait
stop_live
$M billing summary | grep -E 'Metered|Credits|Billed'
A=runs/arena/native-v5-512x8
{
  echo "== schedule seed 0"
  uv run --quiet python analysis/compare_r2.py baseline=$A r6-f25=$A-r6-f25-16000-s15500 ctl=$A-r9-ft2000-ctl-s2000 \
    att01=$A-r9-ft2000-att01-s2000 att05=$A-r9-ft2000-att05-s2000 att10=$A-r10-ft2000-att10-s2000 \
    att20=$A-r10-ft2000-att20-s2000 att05-4k=$A-r10-ft4000-att05-s4000
  echo "== schedule seed 1"
  uv run --quiet python analysis/compare_r2.py r6-f25=$A-r6-f25-16000-s15500-seed1 att05=$A-r9-ft2000-att05-s2000-seed1
  O=(r6f25=$A-r6-f25-16000-s15500 att05=$A-r9-ft2000-att05-s2000 att10=$A-r10-ft2000-att10-s2000
     att20=$A-r10-ft2000-att20-s2000 att05-4k=$A-r10-ft4000-att05-s4000 teacher=runs/dagger/control-4k)
  $PY analysis/attack_outcomes.py $O --max 300
  $PY analysis/hit_context.py $O --max 300
  $PY analysis/defense_analysis.py $O --max 300
} > runs/logs/r10-compare.txt 2>&1
cat runs/logs/r10-compare.txt
say "all done"
