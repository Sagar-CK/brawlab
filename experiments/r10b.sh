#!/bin/zsh
# Round 10, continued: r10.sh's lane B would not have waited for att05's seed-1 evaluation (a wait on a sibling
# process returns at once), so its main shell was stopped at 19:32 and this takes over from there: wait for the
# three trainings and that evaluation (still running as orphans of r10.sh), then the two lanes and the comparison.
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
A10=v5-512x8-r10-ft2000-att10 A20=v5-512x8-r10-ft2000-att20 L05=v5-512x8-r10-ft4000-att05
gone() { while kill -0 $@ 2>/dev/null; do sleep 15; done; }
gone 11615 11662 11691
say "round 10 trainings done"
lane_a() { finished $A10 && evaluate $A10 2000 1; finished $L05 && evaluate $L05 4000 1; }
lane_b() { gone 11598; finished $A20 && evaluate $A20 2000 4; evaluate v5-512x8-r6-f25-16000 15500 4 1; }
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
