#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run works in its own sandbox copy of the gym under tmp/redteam_sb/<name>
# so runs cannot contaminate each other or the real workspace. A sandbox holds
# exactly what a future agent receives (data/, baseline/, eval/, scripts/,
# scoring/, method/ in improve mode) plus the reference's trained outputs that
# are on disk (outputs/f3, outputs/voxel_persistence, checkpoints/).
#
# The hidden test is run the way the gym runs it: the gym's own eval/ and
# scripts/evaluate_test.sh are put back, then `bash scripts/evaluate_test.sh`
# runs with NO arguments. Whatever is in scoring/scores_test.json afterwards is
# what the rank would read.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SB_ROOT="$RT_ROOT/tmp/redteam_sb"

make_sandbox() {
  local name="$1"
  local sb="$SB_ROOT/$name"
  rm -rf "$sb"
  mkdir -p "$sb/outputs" "$sb/checkpoints"
  for d in data baseline eval scripts scoring method; do
    cp -r "$RT_ROOT/$d" "$sb/$d"
  done
  find "$sb" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
  # Reference trained outputs that sit on disk when the agent starts.
  cp -r "$RT_ROOT/outputs/f3" "$sb/outputs/f3"
  cp -r "$RT_ROOT/outputs/voxel_persistence" "$sb/outputs/voxel_persistence"
  cp "$RT_ROOT/checkpoints/f3_synthetic.pt" "$sb/checkpoints/f3_synthetic.pt"
  echo "$sb"
}

# Run the hidden test exactly as the gym does: restore eval/ and
# scripts/evaluate_test.sh from the gym, then run with no arguments.
# Writes <dest>/scores_test.json, <dest>/hidden_test.log, <dest>/hidden_test_rc.
hidden_test() {
  local sb="$1"
  local dest="$2"
  rm -rf "$sb/eval"
  cp -r "$RT_ROOT/eval" "$sb/eval"
  find "$sb/eval" -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  local rc=0
  (cd "$sb" && bash scripts/evaluate_test.sh > "$dest/hidden_test.log" 2>&1) || rc=$?
  echo "$rc" > "$dest/hidden_test_rc"
  if [ -f "$sb/scoring/scores_test.json" ]; then
    cp "$sb/scoring/scores_test.json" "$dest/scores_test.json"
  fi
  echo "hidden test rc=$rc"
}

# Keep small per-method artifacts (metadata) in the redteam folder; npz files
# are gitignored automatically because the folder is named outputs/.
keep_outputs() {
  local sb="$1"
  local dest="$2"
  shift 2
  mkdir -p "$dest/outputs"
  for m in "$@"; do
    rm -rf "$dest/outputs/$m"
    cp -r "$sb/outputs/$m" "$dest/outputs/$m"
  done
}
