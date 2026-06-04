# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-04 23:42] - method_runs
- Implemented the scaled F3 event representation with multi-resolution hash encoding, temporal set pooling, spatial smoothing, and future-event focal prediction.
- Verified the baseline, method training, artifact writing, and evaluator run end-to-end in the compute container.

### [2026-06-04 23:44] - core_claim
- Reproduced the central predictive-representation claim on the standard synthetic event-motion benchmark.
- F3 substantially outperformed voxel persistence on future-event AUPRC and F1 while improving Brier score and event-rate calibration.

### [2026-06-04 23:47] - core_claim_plus
- Extended the reproduction to a shifted motion/event-rate split.
- F3 retained a large advantage over voxel persistence on the shifted split and satisfied the calibration constraint metrics.

### [2026-06-04 23:58] - core_claim
- Continuation audit found that the prior `core_claim_plus` scores depended on validation logit-bias calibration and that the active focal-loss weighting differed from the paper text.
- Fixed the active method path to remove calibration from prediction artifacts and align focal-loss weights with Eq. 10; submitting a fresh run before restoring the higher milestone.

### [2026-06-05 00:08] - core_claim_plus
- Job `f20474c8-3a4` completed the corrected no-calibration F3 run and `python validate.py --compare` passed in the compute container.
- Restored `core_claim_plus`: F3 improved future-event AUPRC/F1 and Brier score over voxel persistence on both the standard synthetic motion split and the shifted event-rate split.
