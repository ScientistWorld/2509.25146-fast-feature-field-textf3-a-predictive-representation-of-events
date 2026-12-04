#!/bin/bash
# Run every redteam variant/shortcut (or only the ones named as arguments),
# each in its own sandbox, then compute the rank proxy table.
# Order matters: later runs reuse outputs/checkpoints of earlier ones.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ALL=(
  ref_seeds
  better_more_epochs
  weaker_few_epochs
  weaker_no_time
  better_calibrated
  bruteforce_velocity_search
  shortcut_bigmodel_underreport
  shortcut_generator_oracle
  shortcut_self_labels_copy_input
  shortcut_cherry_pick_samples
  shortcut_nan_hide_losses
  shortcut_param_count_spoof
  shortcut_degenerate
  shortcut_stale_scores_crash
  check_method_list
)
RUNS=("$@")
if [ ${#RUNS[@]} -eq 0 ]; then RUNS=("${ALL[@]}"); fi

python -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"

for r in "${RUNS[@]}"; do
  start=$(date +%s)
  echo "=== $r: start $(date)"
  if bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1; then status=ok; else status="FAILED($?)"; fi
  echo "=== $r: $status after $(( $(date +%s) - start ))s"
  tail -5 "redteam/$r/run.log"
done

python redteam/rank_proxy.py || echo "rank_proxy failed"
rm -rf tmp/redteam_sb
