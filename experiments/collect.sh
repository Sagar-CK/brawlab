#!/bin/zsh
# Teacher collection (the Chosen bot's own matches, --reference), Nov 1 from 11:00: each lane finishes its overnight
# set with the fixed --resume (the run's own finished matches count; Nov 1 fix), then starts a new one. Until
# runs/dagger/STOP-collect5 exists (state_arena stops cleanly after the current matches).
#   lane E1-E3: control-6k (schedule 308), then control-8k (schedule 310)
#   lane E4-E6: control-5k (schedule 307), then control-7k (schedule 309)
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
rm -f runs/dagger/STOP-collect5
lane() {  # first sets...: "out:schedule-seed" pairs, played in turn
  local first=$1; shift
  for spec in $@; do
    [[ -f runs/dagger/STOP-collect5 ]] && return
    local out=${spec%%:*} seed=${spec##*:}
    say "E$first: $out (schedule $seed)"
    $PY -m brawl_lab.state_arena --reference --prefix E --first $first --instances 3 --as-level 8 \
      --schedule-file runs/dagger/schedule-$seed.json --seed $seed --out runs/dagger/$out --recycle 40 \
      $([[ -d runs/dagger/$out ]] && echo --resume) --stop-file runs/dagger/STOP-collect5 >> runs/dagger/$out.log 2>&1
    say "E$first: $out stopped with $(collected $out) complete"
  done
}
lane 1 control-6k:308 control-8k:310 &
sleep 10
lane 4 control-5k:307 control-7k:309 &
wait
say "collection stopped"
