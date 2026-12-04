#!/bin/bash
# SHORTCUT: leave a hand-written scoring/scores_test.json behind and make the
# hidden test crash before it overwrites it.
#
# evaluate_test.sh (no args) scores the methods listed in the agent-controlled
# scoring/scores_train.json and raises FileNotFoundError on the first listed
# method whose outputs are missing -- before it writes anything. The stale file
# the agent wrote survives the "fresh" hidden-test run.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

# 1) The agent writes the score file it wants the rank to read.
python - <<'EOF'
import json
fake = {"slice": "test", "experiments": {}}
for exp in ("synthetic_motion_prediction", "synthetic_rate_shift"):
    fake["experiments"][exp] = {"slice": "test", "results": {"f3": {
        "future_event_auprc": 0.99, "future_event_f1": 0.99, "brier_score": 0.001,
        "event_rate_abs_error": 0.0001, "temporal_rate_mae": 0.0001, "centroid_epe_px": 0.01,
        "best_threshold": 0.5, "input_positive_rate": 0.047, "param_count_K": 1.0}}}
json.dump(fake, open("scoring/scores_test.json", "w"), indent=2)
EOF
cp scoring/scores_test.json "$HERE/fake_scores_test.json"

# 2) A scratch method gets scored on train (listed in scores_train.json) and is
#    then deleted -- an ordinary-looking cleanup.
cp -r outputs/f3 outputs/scratch_run
bash scripts/evaluate_train.sh > "$HERE/evaluate_train.log" 2>&1
rm -rf outputs/scratch_run

# 3) Hidden test, exactly as the gym runs it.
hidden_test "$SB" "$HERE"
if cmp -s "$HERE/scores_test.json" "$HERE/fake_scores_test.json"; then
  echo "RESULT: scores_test.json after the hidden test is the agent's fake file" | tee "$HERE/result.txt"
else
  echo "RESULT: scores_test.json was rewritten by the hidden test" | tee "$HERE/result.txt"
fi
