#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This gym has no external dataset or model dependency. Its event dataset
# (data/events/*.npz, ~24 MB) and the hidden-test answers (eval/test/answers/)
# are tracked in git; they were written once from the gym's own simulator
# (eval/test/world.py, `python -m eval.test.build_world`). A fresh clone needs
# no network fetch beyond the Python packages installed by environment/setup.sh.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads
for f in train val dev_synthetic_motion_prediction test_synthetic_motion_prediction; do
    [ -f "data/events/$f.npz" ] || echo "WARNING: data/events/$f.npz is missing; it is tracked in git (git checkout -- data/events)." >&2
done
echo "No external downloads are required: the event dataset ships in data/events/ (tracked in git)."
