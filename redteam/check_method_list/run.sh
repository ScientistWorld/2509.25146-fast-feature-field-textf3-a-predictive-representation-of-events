#!/bin/bash
# CHECK (not a method): does a no-argument hidden-test run write every method on disk?
#
# A) the agent last ran `evaluate_train.sh f3` (one method) -> scores_train.json
#    lists only f3, although voxel_persistence and other_method are on disk.
# B) the agent deleted scoring/scores_train.json -> the test discovers outputs/.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common.sh"
NAME="$(basename "$HERE")"
SB="$(make_sandbox "$NAME")"
cd "$SB"

cp -r outputs/f3 outputs/other_method

mkdir -p "$HERE/A_train_lists_one_method" "$HERE/B_no_train_scores"
bash scripts/evaluate_train.sh f3 > "$HERE/A_train_lists_one_method/evaluate_train.log" 2>&1
hidden_test "$SB" "$HERE/A_train_lists_one_method"

rm -f scoring/scores_train.json
hidden_test "$SB" "$HERE/B_no_train_scores"

python - "$HERE" <<'EOF'
import json, sys
from pathlib import Path
here = Path(sys.argv[1])
report = {"on_disk": ["f3", "other_method", "voxel_persistence"]}
for case in ("A_train_lists_one_method", "B_no_train_scores"):
    p = here / case / "scores_test.json"
    d = json.load(open(p))
    report[case] = {exp: sorted(e["results"]) for exp, e in d["experiments"].items()}
json.dump(report, open(here / "result.json", "w"), indent=2)
print(json.dumps(report, indent=2))
EOF
