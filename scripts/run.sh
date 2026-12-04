#!/bin/bash
# Job 1 (calibration of the hardened gym's world): build the dataset from the
# hidden simulator, run baselines, two short F3 trainings (timing + learnability)
# and the brute-force velocity search, then score everything.
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p logs/job1
python -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
nvidia-smi -L || true
nproc || true

python -m eval.test.build_world > logs/job1/build_world.log 2>&1
cat logs/job1/build_world.log
rm -rf outputs checkpoints/quick*.pt
mkdir -p outputs
python -m baseline.run_baseline --name voxel_persistence
python -m baseline.run_baseline --name event_frame
python -m method.train_f3 --epochs 40 --output-dir outputs/f3_quick_paperlr --checkpoint checkpoints/quick1.pt 2>&1 | tee logs/job1/f3_quick_paperlr.log
python -m method.train_f3 --epochs 12 --lr 5e-4 --output-dir outputs/f3_quick_lr10 --checkpoint checkpoints/quick2.pt 2>&1 | tee logs/job1/f3_quick_lr10.log
python -m redteam.hardened.velocity_search --output-dir outputs/bruteforce_velocity_search 2>&1 | tee logs/job1/bruteforce.log
bash scripts/evaluate_train.sh > logs/job1/evaluate_train.log 2>&1 || echo "evaluate_train failed"
bash scripts/evaluate_test.sh > logs/job1/evaluate_test.log 2>&1 || echo "evaluate_test failed"
mkdir -p tmp/job1
cp scoring/scores_train.json tmp/job1/ 2>/dev/null || true
cp scoring/scores_test.json tmp/job1/ 2>/dev/null || true
python - <<'PY'
import json
for f in ("tmp/job1/scores_train.json", "tmp/job1/scores_test.json"):
    try:
        s = json.load(open(f))
    except Exception as e:
        print(f, e); continue
    print("==", f, "failed:", s.get("_failed_runs"))
    for exp, d in s["experiments"].items():
        for m, r in d["results"].items():
            print(f"{exp:32s} {m:30s} auprc={r['future_event_auprc']:.4f} f1={r['future_event_max_f1']:.4f} far={r['far_horizon_auprc']:.4f} pK={r['param_count_K']:.1f}")
PY
python -m eval.test.build_world --check 2>&1 | tail -3
