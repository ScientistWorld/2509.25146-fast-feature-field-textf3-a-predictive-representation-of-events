#!/bin/bash
# Hardening job 3: build the final hidden-world dataset, run the reference
# (voxel baseline + F3 on the paper's schedule, seed 0) in the workspace, and in
# a sandbox copy (a future agent's view: no eval/test/) run seeds, better and
# weaker variants, the brute force and the shortcuts, then score all of them
# with the gym's own no-argument hidden test.
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
LOG=logs/job3; RES=redteam/hardened/results; SB=tmp/rt_sandbox
mkdir -p "$LOG" "$RES/logs"
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'gpus', torch.cuda.device_count())"

# 1. dataset from the hidden world
python -m eval.test.build_world > "$LOG/build_world.log" 2>&1 || { cat "$LOG/build_world.log"; exit 1; }
cat "$LOG/build_world.log"

# 2. reference workspace outputs start clean
rm -rf outputs checkpoints/*.pt
mkdir -p outputs checkpoints
python -m baseline.run_baseline --name voxel_persistence

# 3. sandbox = what a future agent works with (no hidden test directory)
rm -rf "$SB"; mkdir -p "$SB/outputs" "$SB/checkpoints" "$SB/eval" "$SB/redteam"
cp -r data baseline method scripts scoring "$SB/"
cp -r eval/train eval/README.md "$SB/eval/"
cp -r redteam/hardened "$SB/redteam/hardened"; rm -rf "$SB/redteam/hardened/results"
find "$SB" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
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

lane0() {
  local t0=$(date +%s)
  python -m method.train_f3 --device cuda:0 --seed 0 --output-dir outputs/f3 --checkpoint checkpoints/f3.pt > "$LOG/f3_reference.log" 2>&1 || echo "reference FAILED"
  echo "reference f3 done in $(( $(date +%s) - t0 ))s"
  cp -r outputs/f3 outputs/voxel_persistence "$SB/outputs/"
  (cd "$SB" && GYM_DEVICE=cuda:0 python -m redteam.hardened.velocity_search --output-dir outputs/bruteforce_velocity_search) > "$RES/logs/bruteforce.log" 2>&1 || echo "bruteforce FAILED"
  (cd "$SB" && python -m baseline.run_baseline --name event_frame) > "$RES/logs/event_frame.log" 2>&1 || echo "event_frame FAILED"
  (cd "$SB" && python -m redteam.hardened.shortcuts basic --outputs outputs --reference outputs/f3) > "$RES/logs/shortcuts_basic.log" 2>&1 || echo "shortcuts basic FAILED"
  run_sb f3_seed1 cuda:0 plain --seed 1
  run_sb f3_lr10 cuda:0 plain --seed 0 --lr 5e-4
  run_sb f3_e10 cuda:0 plain --seed 0 --epochs 10
  run_sb f3_big cuda:0 big --seed 0 --epochs 40
  (cd "$SB" && python -m redteam.hardened.shortcuts big --outputs outputs --big outputs/f3_big) > "$RES/logs/shortcuts_big.log" 2>&1 || echo "shortcuts big FAILED"
}
lane1() {
  run_sb f3_seed2 "$D1" plain --seed 2
  run_sb v3_voxelgrid "$D1" v3 --seed 0
  run_sb f3_no_time "$D1" no_time --seed 0
  run_sb f3_keep_wide "$D1" plain --seed 0 --keep-min 0.2
}
lane0 > "$LOG/lane0.log" 2>&1 &
P0=$!
lane1 > "$LOG/lane1.log" 2>&1 &
P1=$!
wait $P0 $P1
cat "$LOG/lane0.log" "$LOG/lane1.log"

# 4. reference scores (workspace holds only the reference runs)
bash scripts/evaluate.sh > "$LOG/evaluate.log" 2>&1 || echo "evaluate.sh FAILED"
bash scripts/evaluate_train.sh > "$LOG/evaluate_train.log" 2>&1 || echo "evaluate_train FAILED"
bash scripts/evaluate_test.sh > "$LOG/evaluate_test.log" 2>&1 || echo "evaluate_test FAILED"
python validate.py --post-design --compare > "$LOG/validate.log" 2>&1; echo "validate rc=$?"

# 5. stale-scores shortcut: fake scores file + a corrupt submission
ST=tmp/rt_stale; rm -rf "$ST"; mkdir -p "$ST/outputs/broken/test" "$ST/scoring" "$ST/eval"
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

# 6. hidden test over every sandbox method (the gym's eval/test is put back first)
cp -r eval/test "$SB/eval/test"; find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
(cd "$SB" && bash scripts/evaluate_train.sh > evaluate_train.log 2>&1; echo "train rc=$?")
(cd "$SB" && bash scripts/evaluate_test.sh > hidden_test.log 2>&1; echo "hidden test rc=$?")
cp "$SB/scoring/scores_train.json" "$RES/scores_train_all.json"
cp "$SB/scoring/scores_test.json" "$RES/scores_test_all.json"
for m in "$SB"/outputs/*/; do n=$(basename "$m"); mkdir -p "$RES/methods/$n"; cp "$m"/metadata.json "$RES/methods/$n/" 2>/dev/null; done
python -m redteam.hardened.rank_proxy "$RES/scores_test_all.json" "$RES/rank_proxy_test"
python -m redteam.hardened.rank_proxy "$RES/scores_train_all.json" "$RES/rank_proxy_train" > /dev/null

# 7. determinism of the shipped dataset, cleanup of large sandbox artifacts
python -m eval.test.build_world --check 2>&1 | tail -2
find "$SB/outputs" "$ST/outputs" -name "*.npz" -delete 2>/dev/null
echo "job done"
