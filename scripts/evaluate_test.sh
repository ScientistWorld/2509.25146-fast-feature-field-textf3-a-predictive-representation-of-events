#!/bin/bash
# Hidden-test evaluator for the gym. Run with no arguments.
#
# Scores EVERY method directory under outputs/ (each must hold
# test/<experiment>.npz with "probs" and a weights.pt / weights.npz) against
# the hidden future events in eval/test/answers/, and writes
# scoring/scores_test.json. Any stale scores file is deleted first, so a crash
# can never leave old numbers behind. A broken submission is scored as a failed
# run (worst value in every metric) instead of stopping the evaluation.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
rm -f scoring/scores_test.json

python -m eval.test.evaluate_predictions --outputs-root outputs --scores scoring/scores_test.json
