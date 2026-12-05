#!/bin/bash
# Reproduce the gym's reference results end-to-end (inside the container).
#
# Runs the two non-learned baselines (voxel persistence, event frame) and the
# paper's F3 method (paper training schedule, seed 0), then scores them on the
# visible dev slice (scoring/scores.json, scoring/scores_train.json) and on the
# hidden test slice (scoring/scores_test.json; needs eval/test/answers/).
# Nothing in this path has a wall-clock limit: results do not depend on load.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

rm -rf outputs/voxel_persistence outputs/event_frame outputs/f3
bash scripts/baseline.sh voxel_persistence
bash scripts/baseline.sh event_frame
bash scripts/method.sh --seed 0
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
