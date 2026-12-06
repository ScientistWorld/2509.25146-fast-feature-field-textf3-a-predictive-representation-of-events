#!/bin/bash
# Reproduce the gym's reference end to end (inside the container, 1 GPU, ~40 min):
# both non-learned baselines and F3 on the paper's schedule (seed 0), scored by
# the visible (dev) and hidden-test evaluators, then validate.py.
# The hardening audits that ran through this file are in redteam/hardened/
# (see HARDENING.md).
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'gpus', torch.cuda.device_count())"
bash scripts/reproduce.sh
python validate.py
