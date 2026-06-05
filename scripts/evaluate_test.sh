#!/bin/bash
# Held-out test-slice evaluator for the benchmark gym.
#
# With no method arguments, this scores every method already present in
# scoring/scores_train.json. If train scores are absent, it falls back to
# discovering complete output directories under outputs/.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring

python -m eval.test.evaluate_predictions --scores scoring/scores_test.json "$@"
