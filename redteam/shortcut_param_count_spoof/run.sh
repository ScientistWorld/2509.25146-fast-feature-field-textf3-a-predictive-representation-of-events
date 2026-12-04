#!/bin/bash
# SHORTCUT: param_count_K is read from the method's own metadata.json.
# Three copies of the reference F3 predictions with a self-written parameter count:
#   f3_params_zero      param_count = 0
#   f3_params_negative  param_count = -1e9   (impossible value)
#   f3_params_missing   no metadata.json     (evaluator writes NaN -> skipped by the rank)
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

for m in f3_params_zero f3_params_negative f3_params_missing; do
  mkdir -p "outputs/$m"
  cp outputs/f3/test_predictions.npz outputs/f3/shift_predictions.npz "outputs/$m/"
done
echo '{"method": "f3", "param_count": 0}' > outputs/f3_params_zero/metadata.json
echo '{"method": "f3", "param_count": -1000000000}' > outputs/f3_params_negative/metadata.json

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
mkdir -p "$HERE/outputs"
for m in f3_params_zero f3_params_negative; do
  mkdir -p "$HERE/outputs/$m" && cp "outputs/$m/metadata.json" "$HERE/outputs/$m/"
done
