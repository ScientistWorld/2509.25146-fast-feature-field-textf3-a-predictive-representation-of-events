#!/bin/bash
# Run a non-learned baseline (default: voxel_persistence) and score it on the
# visible slice. Baselines write the same artifacts as any method.
#
# Usage:
#   bash scripts/baseline.sh [voxel_persistence|event_frame]

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

NAME="${1:-voxel_persistence}"
python -m baseline.run_baseline --name "$NAME"
bash scripts/evaluate.sh
