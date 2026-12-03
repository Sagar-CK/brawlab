#!/bin/zsh
# Nov 1 morning: sft2-att05 won 39 of 180 (att05 31 of 180), but 28 of 90 on seed 0 and 11 of 90 on seed 1; a third
# schedule (seed 2) for both settles which is best (270 paired matches).
cd "$(dirname "$0")/.."
source experiments/lib.sh
caffeinate -is -w $$ &!
evaluate v5-512x8-r9-ft2000-att05 2000 1 2 &
evaluate v5-512x8-r14-sft2-att05 2000 4 2 &
wait
A=runs/arena/native-v5-512x8
uv run --quiet python analysis/compare_r2.py att05=$A-r9-ft2000-att05-s2000-seed2 sft2-att05=$A-r14-sft2-att05-s2000-seed2 > runs/logs/r15-eval-seed2.txt 2>&1
cat runs/logs/r15-eval-seed2.txt
say "all done"
