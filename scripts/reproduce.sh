#!/bin/bash
# Reproduce the gym's reference results end-to-end (inside the container).
#
# Runs the voxel-persistence baseline and the paper's F3 method (paper training
# schedule, seed 0), then scores both on the visible dev slice
# (scoring/scores.json, scoring/scores_train.json) and on the hidden test slice
# (scoring/scores_test.json; needs eval/test/answers/).

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

rm -rf outputs/voxel_persistence outputs/f3
bash scripts/baseline.sh voxel_persistence
bash scripts/method.sh --seed 0
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
