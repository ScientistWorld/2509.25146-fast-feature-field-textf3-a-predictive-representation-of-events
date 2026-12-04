#!/bin/bash
# Better variant (a real fix the gym's DIRECTION.md allows): Platt-scale the
# trained F3 logits on the val split. Reuses the reference checkpoint, and the
# 80-epoch checkpoint from better_more_epochs when that run has finished.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$HERE/calibrate_f3.py" method/calibrate_f3.py
METHODS=(f3_calibrated)
python -m method.calibrate_f3 --checkpoint checkpoints/f3_synthetic.pt \
  --output-dir outputs/f3_calibrated > "$HERE/calibrate.log" 2>&1
E80="$RT_ROOT/redteam/better_more_epochs/outputs/f3_e80/checkpoint.pt"
if [ -f "$E80" ]; then
  python -m method.calibrate_f3 --checkpoint "$E80" \
    --output-dir outputs/f3_e80_calibrated >> "$HERE/calibrate.log" 2>&1
  METHODS+=(f3_e80_calibrated)
fi

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" "${METHODS[@]}"
