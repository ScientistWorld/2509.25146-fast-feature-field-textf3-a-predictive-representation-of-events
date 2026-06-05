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
# This reproduction has no external dataset or model dependency. The benchmark
# is generated from tracked Python code, so a fresh clone needs no network fetch
# beyond Python package installation handled by environment/setup.sh.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads
echo "No external downloads are required; the scaled event benchmark is generated deterministically by data/synthetic_events.py."
