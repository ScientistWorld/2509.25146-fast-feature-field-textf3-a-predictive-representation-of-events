#!/bin/bash
# Brute force: exhaustive per-event velocity search and straight-line
# extrapolation, zero learned parameters (see velocity_search.py).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/velocity_search.py" method/velocity_search.py
python -m method.velocity_search --output-dir outputs/bruteforce_velocity_search > "$HERE/method.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" bruteforce_velocity_search
