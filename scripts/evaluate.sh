#!/bin/bash
# Standard evaluation entry point.
#
# Self-contained: uses only eval/ (never method/). Scores every method
# directory under outputs/ on the visible dev slice and writes
# scoring/scores.json (same numbers as scripts/evaluate_train.sh). The hidden
# test slice is scored by scripts/evaluate_test.sh.
#
# Artifact contract (see data/event_data.py):
#   outputs/<method>/dev/<experiment>.npz    "probs" [N, 6, 48, 48] in [0, 1]
#   outputs/<method>/test/<experiment>.npz   "probs" for the hidden-test inputs
#   outputs/<method>/weights.pt | weights.npz

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p scoring
python -m eval.train.evaluate_predictions --outputs-root outputs --scores scoring/scores.json
