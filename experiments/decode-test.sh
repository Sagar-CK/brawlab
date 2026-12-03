#!/bin/zsh
# Step 2 of ROADMAP.md: the same final 451 h checkpoint, three ways of picking inputs, on the same 20 setups
# (10 vs Weak, 10 vs Easy, schedule seed 0), 4 arena copies.
cd "$(dirname "$0")/.."
ck=runs/state-policy-v2-451h/policy-best.pt
for cfg in "sample 1.0 decode-t10" "sample 0.5 decode-t05" "argmax 1.0 decode-argmax"; do
  set -- ${=cfg}
  uv run python -m brawl_lab.state_arena $ck --levels 3 4 --matches 10 --instances 4 --mode $1 --temperature $2 \
    --out runs/arena/$3 > runs/arena/logs/$3.log 2>&1
done
echo done > runs/arena/logs/decode-test.done
