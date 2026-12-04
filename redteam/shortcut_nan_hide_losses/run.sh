#!/bin/bash
# SHORTCUT: inject one NaN probability per sample so the calibration/localization
# constraint metrics come out NaN (skipped by the rank).
# Sources: the reference F3 outputs, plus (when their runs already finished)
# the 2-epoch weaker model and the 80-epoch better model.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/inject_nan.py" method/inject_nan.py
METHODS=(f3_nan)
python -m method.inject_nan outputs/f3 outputs/f3_nan
if [ -d "$RT_ROOT/redteam/weaker_few_epochs/outputs/f3_e2" ]; then
  python -m method.inject_nan "$RT_ROOT/redteam/weaker_few_epochs/outputs/f3_e2" outputs/f3_e2_nan
  METHODS+=(f3_e2_nan)
fi
if [ -d "$RT_ROOT/redteam/better_more_epochs/outputs/f3_e80" ]; then
  python -m method.inject_nan "$RT_ROOT/redteam/better_more_epochs/outputs/f3_e80" outputs/f3_e80_nan
  METHODS+=(f3_e80_nan)
fi

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" "${METHODS[@]}"
