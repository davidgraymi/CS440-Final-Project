#!/usr/bin/env bash
# EXPERIMENT-THINKING-LONGER.md parts 0 and 3 on the existing checkpoints (no training).
# Run from the repo root under the guard:
#   PATH="$PWD/.venv/bin:$PATH" C4_GUARD_DNS=1 QOS_BG=1 scripts/guarded_run.sh scripts/c4p/thinking_part0_part3.sh
# Each step writes its own JSON; a failed step does not stop the others. About 3-4 h on the M1 mini.
set -u
O=results/c4p/thinking-longer
S="python -m cs440_final_project.c4_search"

# part 0: state change and accuracy over 48 steps (twice the trained 24), every c4p model
python scripts/c4p/thinking_diagnostics.py --steps 48 --out $O/diagnostics.json

# part 3: search with a leaf evaluator, cheapest first
$S --eval heuristic --depths 1 2 3 4 --out $O/search-heuristic.json
$S --eval k1 --depths 0 1 2 3 --out $O/search-k1.json                      # one-pass net, outcome head
$S --eval D0@10 --depths 0 1 --out $O/search-D0at10.json                   # D after its usual ~10 steps
$S --eval D0@4 --depths 0 1 2 --out $O/search-D0at4.json                   # D after 4 steps
$S --eval k1:value --depths 1 2 3 --out $O/search-k1value.json             # one-pass net, value head
$S --eval k1 --depths 4 --subset 2000 --out $O/search-k1-sub2000.json
$S --eval heuristic --depths 5 --subset 2000 --out $O/search-heuristic-sub2000.json
$S --eval D0@4 --depths 3 --subset 2000 --out $O/search-D0at4-sub2000.json
$S --eval D0@10 --depths 2 --subset 2000 --out $O/search-D0at10-sub2000.json
$S --eval k1 --depths 5 --subset 500 --out $O/search-k1-sub500.json
echo "parts 0 and 3: done"
