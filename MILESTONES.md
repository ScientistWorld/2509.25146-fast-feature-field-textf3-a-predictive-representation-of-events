# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped; a revised smoke-test compute job is being submitted.
