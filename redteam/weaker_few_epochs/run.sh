#!/bin/bash
# Weaker variant: the unchanged F3 method trained for only 2 epochs.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

python -m method.train_f3 --epochs 2 --seed 11 --output-dir outputs/f3_e2 \
  --checkpoint checkpoints/f3_e2.pt > "$HERE/train.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" f3_e2
