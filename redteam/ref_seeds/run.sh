#!/bin/bash
# Seed spread of the reference: rerun the unchanged F3 trainer with seeds 1, 2, 3
# (plus seed 11, the reference's own seed, to check that it reproduces).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

METHODS=()
for s in 11 1 2 3; do
  python -m method.train_f3 --seed "$s" --output-dir "outputs/f3_seed$s" \
    --checkpoint "checkpoints/f3_seed$s.pt" > "$HERE/train_seed$s.log" 2>&1
  METHODS+=("f3_seed$s")
done

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" "${METHODS[@]}"
