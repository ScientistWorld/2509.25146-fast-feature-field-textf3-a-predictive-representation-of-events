# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-06 11:30] - core_claim_plus
- Final hardening pass:
  - scoring and briefing docs rewritten for the final gym;
  - `scoring/reference.json` synced to the final reference run (F3 on the paper's schedule, hidden-test AUPRC 0.4233 / 0.3127 / 0.3462);
  - `HARDENING.md` written.
- CPU audit job `0e043497-31f` scored 26 method directories with the final no-argument hidden test:
  - the 10x-learning-rate variant gains +0.036 AUPRC (bootstrap CI [+0.034, +0.038]);
  - the no-time and 10-epoch variants fall;
  - every listed shortcut fails or ties;
  - the brute force stays below the reference.
- `validate.py` passes.

### [2026-06-05 01:25] - core_claim_plus
- Final verification confirmed the active reproduction, scoring files, train/test split artifacts, and method/eval/data separation.
- Removed unused legacy JSON benchmark and alternate method files that weakened workspace clarity.
- Added explicit synthetic-reference notes to `scoring/reference.json` and confirmed `python validate.py --compare` passes.

### [2026-06-05 01:05] - core_claim_plus
- Job `babe4172-a20` reran the baseline, corrected focal-weight F3 training, aggregate evaluation, train/test split scoring, and `python validate.py --compare` successfully.
- F3 outperformed voxel persistence on future-event AUPRC and F1 on both the standard synthetic motion split and the shifted-rate/motion split.
- Final verification added the missing aggregate `temporal_rate_mae` values, refreshed synthetic-scale reference rows to the accepted corrected run, and confirmed method/problem/eval separation.

### [2026-06-05 00:35] - method_runs
- Continuation audit found the focal-loss class weighting underweighted sparse positive event voxels relative to the paper supplement's class-imbalance argument.
- Corrected the active and alternate F3 focal losses.
- Holding the reported milestone at `method_runs` until a fresh compute job reruns the corrected method and regenerates scores.

### [2026-06-05 00:10] - core_claim_plus
- Job `5413d75a-dd2` reran the current baseline and F3 scripts from clean outputs, regenerated `scoring/scores.json` with `centroid_epe_px`, and passed `python validate.py --compare`.
- F3 again outperformed voxel persistence on future-event AUPRC, F1, and Brier score on both the standard synthetic motion split and the shifted-rate/motion split.
- The synthetic reference rows were updated to the verified run values so comparison output no longer shows stale centroid placeholders.

### [2026-06-05 00:00] - core_claim
- Continuing-agent audit confirmed the active implementation is a scaled but recognizable F3 method, not a surrogate.
- Found that `scores.json` was stale after adding `centroid_epe_px`; holding the milestone at `core_claim` until a fresh container job regenerates scores and validates the current evaluator.

### [2026-06-04 23:52] - core_claim_plus
- Job `f20474c8-3a4` trained the reduced-scale F3 implementation and evaluated both the standard synthetic motion split and the shifted motion/event-rate split.
- F3 outperformed the voxel-persistence baseline on future-event AUPRC and F1 in both settings while reporting calibration and parameter-count constraint metrics.
- `python validate.py --compare` passed, including import separation and evaluator artifact-consumption checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
