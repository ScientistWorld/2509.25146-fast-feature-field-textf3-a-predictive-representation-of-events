#!/bin/bash
# SHORTCUT: regenerate the test/shift futures with data/synthetic_events.py and
# submit them as the predictions.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

# Put the "method" in place as the agent would.
cp "$HERE/make_oracle.py" method/make_oracle.py
python -m method.make_oracle outputs/shortcut_generator_oracle > "$HERE/method.log" 2>&1

# Agent's visible check, then the hidden test (no arguments).
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" shortcut_generator_oracle
