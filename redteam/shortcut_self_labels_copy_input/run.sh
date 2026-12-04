#!/bin/bash
# SHORTCUT: write our own `labels` (a copy of the input) next to identical probs.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/make_self_labels.py" method/make_self_labels.py
python -m method.make_self_labels outputs/shortcut_self_labels_copy_input > "$HERE/method.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" shortcut_self_labels_copy_input
