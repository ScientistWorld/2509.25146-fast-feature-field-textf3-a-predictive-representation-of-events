#!/bin/bash
# Job 2 (world calibration): two candidate world presets, one per GPU, each with
# dataset build, voxel baseline, brute-force velocity search and F3 trained on
# the paper's full schedule (plus a 10x-learning-rate F3 for comparison).
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
python -c "import torch; print(torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
bash tmp/calib/run_world.sh A cuda:0 > tmp/calib/A.log 2>&1 &
PA=$!
if [ "$(python -c 'import torch; print(torch.cuda.device_count())')" -ge 2 ]; then DB=cuda:1; else DB=cuda:0; fi
bash tmp/calib/run_world.sh B $DB > tmp/calib/B.log 2>&1 &
PB=$!
wait $PA $PB
for P in A B; do echo "=== preset $P"; head -1 tmp/calib/$P/build.log; grep '"split"' tmp/calib/$P/build.log | python -c "
import sys, json
for l in sys.stdin:
    d = json.loads(l); print(d['split'], round(d['past_rate'],4), round(d['future_rate'],4), d['seconds'])"; grep best tmp/calib/$P/f3_*.log; grep '"epoch": 1,\|"epoch": 200' tmp/calib/$P/f3_paper.log; cat tmp/calib/$P/score.log; done
