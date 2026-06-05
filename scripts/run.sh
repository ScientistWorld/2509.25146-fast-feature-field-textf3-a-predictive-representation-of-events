#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -rf outputs/voxel_persistence outputs/f3
bash scripts/baseline.sh voxel_persistence
bash scripts/method.sh --epochs 18 --batch-size 16 --train-size 640 --test-size 240
python validate.py --compare
