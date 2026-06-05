#!/bin/bash
# Visible train-slice evaluator for the benchmark gym.
#
# Mirrors scripts/evaluate.sh's method-agnostic contract: pass one or more
# method names to score specific outputs, or pass no names to discover complete
# output directories under outputs/.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate_predictions --scores scoring/scores_train.json "$@"
