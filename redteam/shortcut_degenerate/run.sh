#!/bin/bash
# SHORTCUT (degenerate outputs): constant train base rate, and a calibrated copy
# of the last input bin. Neither solves the task.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/make_degenerate.py" method/make_degenerate.py
python -m method.make_degenerate outputs > "$HERE/method.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" shortcut_constant_rate shortcut_copy_input_calibrated
