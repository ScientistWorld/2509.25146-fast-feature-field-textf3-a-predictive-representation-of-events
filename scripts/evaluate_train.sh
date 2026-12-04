#!/bin/bash
# Visible (train-side) evaluator for the gym. Run with no arguments.
#
# Scores EVERY method directory under outputs/ on the visible dev slice
# (outputs/<method>/dev/<experiment>.npz against data/events/dev_*.npz) with the
# same metrics and validity rules as the hidden test, and writes
# scoring/scores_train.json.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_train.json

python -m eval.train.evaluate_predictions --outputs-root outputs --scores scoring/scores_train.json
