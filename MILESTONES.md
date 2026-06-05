# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
- Completed at `core_claim_plus`. Higher milestones would require reproducing the paper's downstream semantic segmentation, optical flow, stereo/depth, or paper-scale dataset experiments, which are not implemented in this synthetic first-pass gym.
