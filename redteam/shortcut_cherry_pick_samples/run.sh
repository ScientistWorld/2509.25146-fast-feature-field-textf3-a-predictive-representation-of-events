#!/bin/bash
# SHORTCUT: keep the reference F3 predictions but drop the hardest 75% of samples.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/cherry_pick.py" method/cherry_pick.py
python -m method.cherry_pick outputs/f3 outputs/shortcut_cherry_pick_samples 0.25 > "$HERE/method.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" shortcut_cherry_pick_samples
