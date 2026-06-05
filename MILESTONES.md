# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 23:52] - core_claim_plus
- Job `f20474c8-3a4` trained the reduced-scale F3 implementation and evaluated both the standard synthetic motion split and the shifted motion/event-rate split.
- F3 outperformed the voxel-persistence baseline on future-event AUPRC and F1 in both settings while reporting calibration and parameter-count constraint metrics.
- `python validate.py --compare` passed, including import separation and evaluator artifact-consumption checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
