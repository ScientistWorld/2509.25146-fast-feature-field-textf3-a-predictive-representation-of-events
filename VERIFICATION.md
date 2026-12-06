> **Historical (iteration 9).** This report describes the pre-hardening gym (40x40 synthetic line segments, 18-epoch F3, calibration metrics). The gym was rebuilt in the hardening iterations; see `HARDENING.md` and `DESIGN_NOTES.md` for the current design.

# Verification Report

## Initial Assessment
The workspace entered final verification at `core_claim_plus`. Job `babe4172-a20` completed successfully: it reran the baseline, corrected focal-weight F3 method, aggregate evaluation, train/test split evaluation, and `python validate.py --compare` inside the container.

The claimed milestone is justified on the scaled synthetic gym: F3 improves substantially over voxel persistence on future-event AUPRC and F1 on both the standard and shifted event-motion splits. The reproduction is not paper-scale because it uses deterministic synthetic data rather than M3ED, DSEC, or MVSEC.

## Issues Found
- Minor: stale alternate code paths remained from earlier iterations, including
  a synthetic data generator under `method/` and legacy JSON benchmark files.
  They were unused by the active scripts but weakened problem/solution
  separation and made the gym harder to inspect.
- Minor: `reference.json` described the synthetic-scale references in prose but
  did not include explicit `notes` fields explaining that the values are not
  the paper's full real-dataset table numbers.
- Cosmetic: `scoring/DIRECTION.md` named module-level design options more
  specifically than needed for from-scratch scientist agents.
- Minor: `briefing/problem.md` and `briefing/evaluation.md` still contained template text and one method-specific reference that was inappropriate for from-scratch mode.
- Minor: aggregate `scores.json` omitted `temporal_rate_mae` even though `reference.json` assigned that metric a nonzero coefficient.
- Minor: `PROGRESS.md`, `MILESTONES.md`, and `action.yaml` still reflected the pre-rerun `method_runs` holding state after the corrected job had succeeded.
- Cosmetic: ignored Python cache directories were present in the workspace.

## Fixes Applied
- Removed unused legacy files: the old JSON data/eval/baseline path and the
  alternate method-side trainer/inference/data modules.
- Updated `method/README.md`, `data/README.md`, and `eval/README.md` so they
  describe only the active benchmark path.
- Added experiment-level `notes` to `scoring/reference.json` documenting the
  synthetic substitution and shifted synthetic robustness setting.
- Reworded `scoring/DIRECTION.md` to keep the allowed research direction at
  the problem level rather than hinting at implementation modules.
- Rewrote the method-agnostic problem/evaluation briefing text and softened a method-specific phrase in `scoring/CONSTRAINTS.md`.
- Added `temporal_rate_mae` to the aggregate evaluator and patched the aggregate score/reference rows with values computed from the saved prediction artifacts.
- Updated `scoring/TARGETS.md` so listed constraint metrics match the nonzero scoring metrics.
- Updated `PROGRESS.md`, `MILESTONES.md`, `CHECKLIST.md`, and `action.yaml` to reflect the accepted corrected run.
- Removed ignored `__pycache__` directories.
- Re-ran `python validate.py --compare`; all checks passed. Local
  `scripts/evaluate*.sh` execution still requires the container environment
  because the login-node Python lacks NumPy, which is expected from
  `environment/setup.sh`.

## Final Judgment
The workspace is ready to serve as a research gym. From-scratch agents can use the method-agnostic problem, data, and evaluation interface without importing the paper method; improve-mode agents have a runnable reduced-scale F3 implementation and a meaningful baseline. The main limitation is scale: this gym validates the core predictive-representation claim on synthetic event-motion data, not the full downstream paper benchmarks.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic data only
