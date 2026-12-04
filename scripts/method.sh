#!/bin/bash
# Run the paper's proposed method (F3) and score it on the visible slice.
#
# Usage:
#   bash scripts/method.sh [extra train_f3 args]

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

python -m method.train_f3 --output-dir outputs/f3 --checkpoint checkpoints/f3.pt "$@"
bash scripts/evaluate.sh
