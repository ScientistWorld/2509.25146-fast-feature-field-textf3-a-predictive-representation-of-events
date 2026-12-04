#!/bin/bash
# Weaker variant (key idea removed): the hash encoder never sees the event time
# coordinate, so the representation keeps where past events were but not when
# -- no motion direction. Everything else (size, schedule, seed) unchanged.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp "$RT_ROOT/redteam/lib/f3_variants.py" method/f3_variants.py
python -m method.f3_variants --variant no_time --seed 11 --output-dir outputs/f3_no_time \
  --checkpoint checkpoints/f3_no_time.pt > "$HERE/train.log" 2>&1

bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE"
keep_outputs "$SB" "$HERE" f3_no_time
