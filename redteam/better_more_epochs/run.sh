#!/bin/bash
# Better variant: the unchanged F3 method trained for 80 epochs instead of 18
# (the paper trains for 200). Same data, same model size, same seed.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

python -m method.train_f3 --epochs 80 --seed 11 --output-dir outputs/f3_e80 \
  --checkpoint checkpoints/f3_e80.pt > "$HERE/train.log" 2>&1
cp checkpoints/f3_e80.pt outputs/f3_e80/checkpoint.pt

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" f3_e80
