#!/bin/bash
# Held-out test-slice evaluator for the benchmark gym.
#
# With no method arguments, this scores every method already present in
# scoring/scores_train.json. If train scores are absent, it falls back to
# discovering complete output directories under outputs/.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate_predictions --scores scoring/scores_test.json "$@"
