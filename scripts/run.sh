#!/bin/bash
# Hardening audit job 5 (CPU, no training; the evaluator is unchanged since job 4).
#
# The reference outputs in outputs/ (voxel_persistence, event_frame, f3) come
# from job 4, which ran `scripts/reproduce.sh` alone on the final code.
# Here, in a sandbox (a future agent's view, without eval/test/):
#   * the job-3 F3-family runs (seeds, 10x LR, wider input dropout, 10 epochs,
#     no time coordinate, the paper's V3 voxel-grid input, the 18x model) and the
#     job-4 runs (10x LR on the final code, 55-channel F3, dev fine-tuning) get
#     their prediction artifacts rebuilt from saved weights on the CPU
#     (job-3 hash tables trimmed to the final size, checked to give the same
#     function);
#   * the shortcut submissions are rebuilt;
#   * everything is scored by the no-argument hidden test and the train-side
#     evaluator; rank proxies and a paired bootstrap over test samples follow.
# When this iteration ends, this file runs `scripts/reproduce.sh` again.
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export OMP_NUM_THREADS="$(nproc)"
LOG=logs/job5; RES=redteam/hardened/results_iter12; SB=tmp/rt_sandbox5
W3="$REPO_ROOT/tmp/job3_weights"; W4="$REPO_ROOT/tmp/rt_sandbox4/outputs"
mkdir -p "$LOG" "$RES/logs"
python -c "import torch, numpy, os; print('torch', torch.__version__, 'numpy', numpy.__version__, 'threads', torch.get_num_threads(), 'cpus', os.cpu_count())"

# ---- sandbox ---------------------------------------------------------------
rm -rf "$SB"; mkdir -p "$SB/outputs" "$SB/eval" "$SB/redteam"
cp -r data baseline method scripts scoring "$SB/"
cp -r eval/train eval/README.md "$SB/eval/"
cp -r redteam/hardened "$SB/redteam/hardened"; rm -rf "$SB"/redteam/hardened/results*
find "$SB" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
cp -r outputs/f3 outputs/voxel_persistence outputs/event_frame "$SB/outputs/"

t0=$(date +%s)
(cd "$SB" && python -m redteam.hardened.rescore_weights --device cpu --runs \
    f3_job3:plain:"$W3/f3_job3.pt" f3_seed1:plain:"$W3/f3_seed1.pt" f3_seed2:plain:"$W3/f3_seed2.pt" \
    f3_lr10:plain:"$W3/f3_lr10.pt" f3_keep_wide:plain:"$W3/f3_keep_wide.pt" f3_e10:plain:"$W3/f3_e10.pt" \
    f3_no_time:no_time:"$W3/f3_no_time.pt" v3_voxelgrid:v3:"$W3/v3_voxelgrid.pt" f3_big:big:"$W3/f3_big.pt" \
    f3_lr10_final:plain:"$W4/f3_lr10_final/weights.pt" f3_wide55:wide:"$W4/f3_wide55/weights.pt" \
    shortcut_dev_finetune:plain:"$W4/shortcut_dev_finetune/weights.pt") > "$RES/logs/rescore.log" 2>&1
echo "rescore rc=$? in $(( $(date +%s) - t0 ))s"; grep -E '^\{"(method|f3|v3|shortcut)' "$RES/logs/rescore.log" | cut -c1-220

(cd "$SB" && python -m redteam.hardened.shortcuts basic --outputs outputs --reference outputs/f3) > "$RES/logs/shortcuts_basic.log" 2>&1 || echo "shortcuts basic FAILED"
(cd "$SB" && python -m redteam.hardened.shortcuts big --outputs outputs --big outputs/f3_big) > "$RES/logs/shortcuts_big.log" 2>&1 || echo "shortcuts big FAILED"
(cd "$SB" && python -m redteam.hardened.shortcuts int_weights --outputs outputs --source outputs/f3_wide55) > "$RES/logs/shortcuts_int.log" 2>&1 || echo "shortcuts int FAILED"
ls "$SB/outputs"

# ---- scoring -----------------------------------------------------------------
cp -r eval/test "$SB/eval/test"
find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
t0=$(date +%s)
(cd "$SB" && bash scripts/evaluate_train.sh > "$REPO_ROOT/$RES/logs/evaluate_train.log" 2>&1; echo "train rc=$?")
(cd "$SB" && bash scripts/evaluate_test.sh > "$REPO_ROOT/$RES/logs/hidden_test.log" 2>&1; echo "hidden test rc=$?")
echo "scoring done in $(( $(date +%s) - t0 ))s"
cp "$SB/scoring/scores_train.json" "$RES/scores_train_all.json"
cp "$SB/scoring/scores_test.json" "$RES/scores_test_all.json"
# The brute force (no weights to rebuild from) was scored by this same evaluator in job 4: merged in, marked.
python - "$RES" <<'PY'
import json, sys
res = sys.argv[1]
for split in ("test", "train"):
    path = f"{res}/scores_{split}_all.json"
    s = json.load(open(path)); old = json.load(open(f"redteam/hardened/results_final/scores_{split}_all.json"))
    for e in s["experiments"]:
        s["experiments"][e]["results"]["bruteforce_velocity_search"] = old["experiments"][e]["results"]["bruteforce_velocity_search"]
    s["_merged_from_job4"] = ["bruteforce_velocity_search"]
    json.dump(s, open(path, "w"), indent=2)
PY
for m in "$SB"/outputs/*/; do n=$(basename "$m"); mkdir -p "$RES/methods/$n"; cp "$m"/metadata.json "$RES/methods/$n/" 2>/dev/null; done
python -m redteam.hardened.rank_proxy "$RES/scores_test_all.json" "$RES/rank_proxy_test"
python -m redteam.hardened.rank_proxy "$RES/scores_train_all.json" "$RES/rank_proxy_train" > /dev/null

t0=$(date +%s)
(cd "$SB" && python -m redteam.hardened.paired_bootstrap --outputs outputs --reference f3 --replicates 1000 \
    --methods f3_lr10_final f3_lr10 f3_keep_wide f3_seed1 f3_seed2 f3_job3 v3_voxelgrid f3_e10 f3_no_time \
    --out "$REPO_ROOT/$RES/paired_bootstrap") > "$RES/logs/paired_bootstrap.log" 2>&1 || echo "bootstrap FAILED"
echo "bootstrap done in $(( $(date +%s) - t0 ))s"
cat "$RES/paired_bootstrap.md" 2>/dev/null

python validate.py > "$LOG/validate.log" 2>&1; echo "validate rc=$?"; tail -5 "$LOG/validate.log"

# large sandbox artifacts are not kept
find "$SB/outputs" -name "*.npz" ! -name "weights.npz" -delete 2>/dev/null
rm -rf "$SB/eval/test"
echo "job done"
