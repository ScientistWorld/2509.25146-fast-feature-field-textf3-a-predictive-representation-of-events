#!/bin/bash
# Redteam audit job (temporary; restored from git afterwards).
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
bash redteam/run_all.sh
