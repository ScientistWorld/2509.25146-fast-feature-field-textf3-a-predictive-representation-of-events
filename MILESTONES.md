# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-04 23:20] - none
- Read the paper and identified the core F3 method: multi-resolution hash encoding of event coordinates, per-pixel temporal sum pooling, local ConvNeXt-style smoothing, and focal-loss future-event prediction.
- Implemented a scaled synthetic event-motion benchmark, voxel-persistence baseline, F3 method code, artifact-based evaluator, scripts, environment files, and scoring docs.
- Static validation of `reference.json` and import separation passes. Runtime training/evaluation still needs a compute job because numpy/torch are not installed on the login node.

### [2026-06-04 23:36] - none
- Job `dbe18308-4ac` exited with code 137 inside the baseline before the F3 method ran.
- Removed baseline dependence on the torch-backed dataset path, made torch imports lazy in the synthetic data module, disabled DataLoader worker processes, and reduced the smoke-test scale before resubmission.

### [2026-06-04 23:40] - method_runs
- Job `037d6be9-121` completed successfully: voxel-persistence baseline ran, F3 trained for 10 epochs, prediction artifacts were written, and `python validate.py --compare` passed.
- F3 beat the baseline on future-event prediction quality on both synthetic splits: test AUPRC/F1 `0.282/0.364` versus baseline `0.057/0.098`; shifted AUPRC/F1 `0.208/0.292` versus baseline `0.050/0.079`.
- The F3 outputs were overconfident and overestimated event rate, so a validation logit-bias calibration step is being added before claiming `core_claim`.

## Stop Justification
- Not stopped; a calibrated larger run is being submitted to target `core_claim`.
