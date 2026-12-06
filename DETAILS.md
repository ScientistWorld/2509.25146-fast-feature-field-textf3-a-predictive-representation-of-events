# Overview

- **Paper ID:** 2509.25146
- **Title:** Fast Feature Field (F3): A Predictive Representation of Events
- **Domain:** Event-based vision / robotic perception
- **TL;DR:** The paper learns a sparse, image-like event representation by predicting future events from past events, then uses it for low-latency perception tasks.

## Short Summary

Event cameras produce high-rate sparse streams that are hard to denoise and hard to feed into standard vision models. F3 represents recent events as a multi-channel image by hash-encoding event coordinates, summing over time per pixel, smoothing spatially, and training the field to predict future events with focal loss. The paper reports that this representation improves semantic segmentation and unsupervised optical flow over event-frame and voxel-grid baselines while remaining fast enough for robotic perception.

## Key Results

- On M3ED car daytime optical flow, F3 reports AEE 5.35 versus 10.99 for V3 and 12.21 for I3.
- On M3ED semantic segmentation, F3 reports 66.28 mIoU versus 54.92 for V3 and 51.71 for I3.
- F3 is reported as low-latency, with HD downstream predictions in the 25-75 Hz range.

---

# Problem Definition

## Research Question

Can sparse asynchronous event-camera streams be transformed into a compact predictive artifact that preserves enough local scene structure and motion to support near-future event forecasting and downstream robotic perception?

## Why It Matters

Event cameras have high dynamic range and microsecond timing, but their raw output is sparse, noisy, high-rate, and awkward for standard vision models. A good representation would make low-latency perception practical for robots operating under fast motion and difficult lighting.

## Success Criteria

A successful system predicts future event occupancy from past events better than simple event-frame or voxel-persistence baselines, remains calibrated under changed event rates and motions, localizes the predicted future activity, and keeps model size modest enough that gains cannot come only from scaling.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

Fast Feature Field (F3), a predictive event representation trained to estimate future events from past events while exploiting event sparsity.

## Approach

The method encodes each past event coordinate `(time, y, x)` with a multi-resolution 3D hash grid, using trilinear interpolation at each level. Encoded events at the same pixel are summed across time, giving a permutation-invariant set representation. A local ConvNeXt V2-style convolutional network smooths these per-pixel pooled features into a multi-channel image-like field. A linear dynamics head predicts future event occupancy from the field, trained with class-weighted focal loss and weight decay; input-event dropout improves robustness.

## Main Claims

Primary: a predictive sparse event representation preserves structure and motion better than event frames or voxel grids, improving downstream perception. Secondary: the same representation is fast, robust across event rates and lighting conditions, and can feed standard image architectures for segmentation, optical flow, stereo/depth, and monocular depth.

---

# Evaluation

This benchmark evaluates future-event prediction from past event-camera observations. Evaluation is method-agnostic: any method may be used as long as it writes prediction artifacts in the expected format.

## Metrics

- Future event AUPRC: average precision over all future spatiotemporal voxels; higher is better and is robust to sparse positives.
- Future event F1: best thresholded F1 over a fixed threshold grid; higher is better.
- Brier score: mean squared error between predicted event probability and binary future occupancy; lower is better.
- Event-rate absolute error: absolute difference between predicted and observed positive voxel rates; lower is better and checks calibration under sparsity.
- Temporal rate MAE: mean absolute error of event rates for each sample and future time bin; lower is better and catches methods that only match the global event density.
- Centroid EPE: average pixel distance between predicted and true future event centroids over future bins; lower is better and checks whether future structure/motion is localized correctly.
- Parameter count: trainable parameters in thousands; lower is better as a resource constraint.

## Baselines and Targets

The reusable gym compares against a simple voxel-persistence baseline on deterministic synthetic event-motion benchmarks. The standard split checks in-distribution future-event prediction; the shifted split changes motion and event-rate statistics to test robustness.

## Evaluation Protocol

Run `scripts/reproduce.sh` or run a method that writes `outputs/<method>/{test,shift}_predictions.npz` with arrays `probs`, `labels`, and `input_positive_rate`. Then run `scripts/evaluate.sh <method names>`. Evaluation must read those artifacts only; it must not regenerate predictions or import method code.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.4h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-04 23:44] - core_claim_plus
- Job `9effb933-57d` completed the calibrated 18-epoch run at the planned scaled benchmark size.
- On `synthetic_motion_prediction`, calibrated F3 achieved AUPRC/F1 `0.357/0.407`, Brier `0.039`, and event-rate error `0.0002`, versus voxel persistence AUPRC/F1 `0.056/0.094`, Brier `0.067`, and event-rate error `0.0054`.
- On the shifted-motion `synthetic_rate_shift` setting, calibrated F3 achieved AUPRC/F1 `0.278/0.344`, Brier `0.037`, and event-rate error `0.0031`, versus voxel persistence AUPRC/F1 `0.049/0.077`, Brier `0.065`, and event-rate error `0.0077`.
- This supports the core future-event predictive representation claim and reproduces it on an additional shifted setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.2h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 12m | **GPU**: 2.7h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
