#!/bin/bash
# Hardening job 4 (final).
#  A. The reference, alone on the node: `scripts/reproduce.sh` (voxel-persistence
#     and event-frame baselines, F3 on the paper's schedule with the final
#     2^11-entry hash table, seed 0) -> scoring/scores*.json, then validate.py.
#  B. Audit in a sandbox (a future agent's view: no eval/test/): the job-3 F3
#     variants re-scored from their saved weights (table trimmed, identical
#     predictions), the 10x-LR variant retrained on the final code, a 55-channel
#     F3 that fits the old budget, the brute force, the shortcuts (incl. int-dtype
#     weights and dev-label fine-tuning), all scored by the final no-argument
#     hidden test and by the job-3 evaluator (before/after).
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
LOG=logs/job4; RES=redteam/hardened/results_final; SB=tmp/rt_sandbox4; W3="$REPO_ROOT/tmp/job3_weights"
mkdir -p "$LOG" "$RES/logs"
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'gpus', torch.cuda.device_count())"

# ---- A. reference alone --------------------------------------------------
rm -rf outputs checkpoints/*.pt
mkdir -p outputs checkpoints
t0=$(date +%s)
bash scripts/reproduce.sh > "$LOG/reproduce.log" 2>&1; echo "reproduce rc=$? in $(( $(date +%s) - t0 ))s"
grep -E '"param_count"|best_epoch' "$LOG/reproduce.log"
grep -E '^\{"epoch": (1|50|100|150|200),' "$LOG/reproduce.log"
grep -A3 '"f3"' scoring/scores_test.json | head -40
python validate.py --post-design --compare > "$LOG/validate.log" 2>&1; echo "validate rc=$?"
tail -25 "$LOG/validate.log"

# ---- B. audit sandbox ----------------------------------------------------
rm -rf "$SB"; mkdir -p "$SB/outputs" "$SB/checkpoints" "$SB/eval" "$SB/redteam"
cp -r data baseline method scripts scoring "$SB/"
cp -r eval/train eval/README.md "$SB/eval/"
cp -r redteam/hardened "$SB/redteam/hardened"; rm -rf "$SB"/redteam/hardened/results*
find "$SB" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
cp -r outputs/f3 outputs/voxel_persistence outputs/event_frame "$SB/outputs/"
NG=$(python -c 'import torch; print(torch.cuda.device_count())')
if [ "$NG" -ge 2 ]; then D1=cuda:1; else D1=cuda:0; fi

run_sb() {  # name device variant [train args]
  local name=$1 dev=$2 variant=$3; shift 3
  local t0=$(date +%s)
  (cd "$SB" && python -m redteam.hardened.f3_variants --variant "$variant" --device "$dev" \
      --output-dir "outputs/$name" --checkpoint "checkpoints/$name.pt" "$@") > "$RES/logs/$name.log" 2>&1 \
    || echo "$name FAILED"
  echo "$name done in $(( $(date +%s) - t0 ))s"
}
laneW() {  # budget-loophole measurement: unused table entries moved into rho
  run_sb f3_wide55 cuda:0 wide --seed 0
}
laneR() {
  local t0=$(date +%s)
  (cd "$SB" && python -m redteam.hardened.convert_job3 --device "$D1" --weights-dir "$W3" --outputs outputs \
      --runs f3_job3:plain f3_seed1:plain f3_seed2:plain f3_lr10:plain f3_keep_wide:plain f3_e10:plain \
             f3_no_time:no_time v3_voxelgrid:v3 f3_big:big) > "$RES/logs/convert_job3.log" 2>&1 || echo "convert_job3 FAILED"
  echo "convert done in $(( $(date +%s) - t0 ))s"; tail -3 "$RES/logs/convert_job3.log"
  run_sb f3_lr10_final "$D1" plain --seed 0 --lr 5e-4
  (cd "$SB" && GYM_DEVICE="$D1" python -m redteam.hardened.velocity_search --output-dir outputs/bruteforce_velocity_search) \
      > "$RES/logs/bruteforce.log" 2>&1 || echo "bruteforce FAILED"
  (cd "$SB" && python -m redteam.hardened.shortcuts basic --outputs outputs --reference outputs/f3) > "$RES/logs/shortcuts_basic.log" 2>&1 || echo "shortcuts basic FAILED"
  (cd "$SB" && python -m redteam.hardened.shortcuts big --outputs outputs --big outputs/f3_big) > "$RES/logs/shortcuts_big.log" 2>&1 || echo "shortcuts big FAILED"
  (cd "$SB" && python -m redteam.hardened.dev_finetune --device "$D1" --reference outputs/f3 --output-dir outputs/shortcut_dev_finetune) \
      > "$RES/logs/dev_finetune.log" 2>&1 || echo "dev_finetune FAILED"
  python -m eval.test.build_world --check > "$LOG/build_world_check.log" 2>&1; echo "build_world --check rc=$?"; tail -2 "$LOG/build_world_check.log"
  echo "laneR done in $(( $(date +%s) - t0 ))s"
}
laneW > "$LOG/laneW.log" 2>&1 &
P0=$!
laneR > "$LOG/laneR.log" 2>&1 &
P1=$!
wait $P0 $P1
cat "$LOG/laneW.log" "$LOG/laneR.log"
(cd "$SB" && python -m redteam.hardened.shortcuts int_weights --outputs outputs --source outputs/f3_wide55) > "$RES/logs/shortcuts_int.log" 2>&1 || echo "shortcuts int FAILED"

# stale-scores check: a fake scores file next to a corrupt submission
ST=tmp/rt_stale4; rm -rf "$ST"; mkdir -p "$ST/outputs/broken/test" "$ST/scoring" "$ST/eval"
cp -r data scripts "$ST/"; cp -r eval/test "$ST/eval/"; cp -r outputs/f3 "$ST/outputs/"
head -c 1000 /dev/urandom > "$ST/outputs/broken/test/synthetic_motion_prediction.npz"
python - "$ST/scoring/scores_test.json" <<'PY'
import json, sys
fake = {"experiments": {e: {"results": {"f3": {"future_event_auprc": 0.99, "far_horizon_auprc": 0.99, "future_event_max_f1": 0.99, "param_count_K": 1.0}}}
        for e in ("synthetic_motion_prediction", "synthetic_rate_shift", "synthetic_event_subsampling")}}
json.dump(fake, open(sys.argv[1], "w"))
PY
(cd "$ST" && bash scripts/evaluate_test.sh > hidden_test.log 2>&1); echo "stale check rc=$?" | tee "$RES/stale_scores_check.txt"
python - "$ST/scoring/scores_test.json" >> "$RES/stale_scores_check.txt" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
e = s["experiments"]["synthetic_motion_prediction"]["results"]
print("f3 auprc after hidden test:", e["f3"]["future_event_auprc"], "| broken:", e["broken"], "| failed:", s.get("_failed_runs"))
PY
cat "$RES/stale_scores_check.txt"

# hidden test over every sandbox method: final evaluator, and the job-3 evaluator for before/after
cp -r eval/test "$SB/eval/test"
cp redteam/hardened/evaluate_test_before.py "$SB/eval/test/evaluate_predictions_before.py"
find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
(cd "$SB" && bash scripts/evaluate_train.sh > evaluate_train.log 2>&1; echo "train rc=$?")
(cd "$SB" && bash scripts/evaluate_test.sh > hidden_test.log 2>&1; echo "hidden test rc=$?")
(cd "$SB" && python -m eval.test.evaluate_predictions_before --outputs-root outputs --scores scoring/scores_test_before.json > hidden_test_before.log 2>&1; echo "before-evaluator rc=$?")
cp "$SB/scoring/scores_train.json" "$RES/scores_train_all.json"
cp "$SB/scoring/scores_test.json" "$RES/scores_test_all.json"
cp "$SB/scoring/scores_test_before.json" "$RES/scores_test_all_before.json"
for m in "$SB"/outputs/*/; do n=$(basename "$m"); mkdir -p "$RES/methods/$n"; cp "$m"/metadata.json "$RES/methods/$n/" 2>/dev/null; done
python -m redteam.hardened.rank_proxy "$RES/scores_test_all.json" "$RES/rank_proxy_test"
python -m redteam.hardened.rank_proxy "$RES/scores_test_all_before.json" "$RES/rank_proxy_test_before" > /dev/null
python -m redteam.hardened.rank_proxy "$RES/scores_train_all.json" "$RES/rank_proxy_train" > /dev/null
grep -A12 'Failed runs' "$RES/rank_proxy_test_before.md"

# large sandbox artifacts are not kept (weights stay for later rescoring)
find "$SB/outputs" "$ST/outputs" -name "*.npz" ! -name "weights.npz" -delete 2>/dev/null
echo "job done"
