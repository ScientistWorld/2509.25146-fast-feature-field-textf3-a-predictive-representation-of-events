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

An event camera reports, for every pixel independently, the moments when the
log intensity of light at that pixel has changed by more than a threshold. Its
output is a sparse, noisy, asynchronous stream rather than a sequence of
images. Can the recent past of such a stream be turned into a compact
representation that captures the scene's local structure and motion well
enough to predict which pixels will fire in the near future?

## The Task in This Gym

Each sample is a short recording from a simulated 48x48 event sensor. The
recording is split into 12 equal time bins; a voxel is 1 when its pixel fired
at least one event (of either polarity) in that bin.

- **Input:** the 6 past bins.
- **Output:** for each of the 6 following bins and each pixel, the
  probability that the pixel fires in that bin.

The scenes contain textured backgrounds seen through a moving camera
(translation, rotation, zoom, acceleration, and sometimes periodic shake like a
legged robot's gait). Independently moving foreground objects occlude each
other. The sensor adds per-pixel threshold mismatch, threshold jitter, hot
pixels, background-activity noise, dropped events and flickering lights.
Events are therefore only partly predictable. Persistence of the past is a weak
predictor, especially several bins ahead, where motion has to be
extrapolated.

Training data come from one "standard" sensor and lighting setting. Two
evaluation settings change the input statistics without retraining:

- a **shifted** setting (faster motion, higher contrast thresholds, lower
  scene contrast, more noise and flicker: a night-time / different-sensor
  analogue);
- a **subsampled** setting, where only 30% of the past events are delivered
  while the future targets keep every event.

## Why It Matters

Event cameras offer microsecond timing and very high dynamic range, which suit
fast robots and difficult lighting. But their raw output is high-rate, sparse
and noisy, and standard vision models do not handle it well. A representation
that keeps the structure and motion in the stream and rejects the noise is the
basis for low-latency perception (segmentation, optical flow, depth). How well
it predicts future events is a direct, label-free measure of how much
structure and motion it has captured.

## Success Criteria

A successful method:
- ranks future event voxels better than simple past-event persistence, on the
  hidden test of the standard setting;
- does so in particular for the later future bins, where motion matters most;
- keeps its advantage when the sensor/lighting regime shifts and when most
  input events are missing, without being retrained on those settings;
- stays within the model-size budget (see `scoring/CONSTRAINTS.md`), so that
  gains come from better use of the events rather than from a bigger model.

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

The benchmark scores future-event prediction from past events. Scoring only
reads the probability files a method writes, so any approach can be evaluated
as long as it writes artifacts in the expected format.

## Data

`data/events/` (loader: `data/event_data.py`) holds fixed, bit-packed binary
event volumes on a 48x48 sensor, with 6 past and 6 future bins:

| file | samples | contents | use |
|---|---|---|---|
| `train.npz` | 10,000 | past + future, standard setting | fitting |
| `val.npz` | 500 | past + future, standard setting | model selection |
| `dev_<experiment>.npz` | 400 each | past + future | visible scoring slice (`scripts/evaluate_train.sh`) |
| `test_<experiment>.npz` | 800 each | past only | inputs of the hidden test |

The futures of the test samples are hidden and used only by the hidden test.

## Experiments

| experiment | weight | setting |
|---|---|---|
| `synthetic_motion_prediction` | 0.50 | standard sensor, lighting and motion |
| `synthetic_rate_shift` | 0.25 | shifted regime (faster motion, higher thresholds, lower contrast, more noise and flicker); not in the training data |
| `synthetic_event_subsampling` | 0.25 | standard regime, but only 30% of the past events are delivered (targets keep every event) |

## Metrics

All metrics pool every future voxel of every test sample of an experiment.

| metric | coefficient | direction | meaning |
|---|---|---|---|
| `future_event_auprc` | 1.0 | higher | average precision (area under the precision-recall curve) over all 6 future bins; threshold-free, does not depend on calibration |
| `far_horizon_auprc` | 0.5 | higher | the same, restricted to future bins 4-6, where persistence of the past stops working and motion has to be predicted |
| `future_event_max_f1` | 0.25 | higher | best F1 over all thresholds of the same precision-recall curve |
| `param_count_K` | 0 (gate) | lower | trained values in the shipped weights file, in thousands; a run above the budget fails (see below) |

Average precision is the step-wise sum over thresholds, with tied scores
treated as a single threshold.

## Validity Rules

The evaluator fixes the ground truth, the test size, the metrics and the
parameter budget. A run is **failed** when any of the following holds:

- `outputs/<method>/weights.pt` or `weights.npz` is missing or unreadable;
- the weights file holds more than 59,353 values (every element of every
  stored array counts, whatever its dtype);
- any experiment's prediction file is missing or unreadable, or is a symlink
  that leaves the method directory;
- a prediction file has no `probs` array, the wrong shape, a non-finite value,
  or a value outside [0, 1].

A failed run gets the worst value in every metric of every experiment
(AUPRC = F1 = 0).

## Baselines

Both baselines are non-learned (`baseline/run_baseline.py`):

- `voxel_persistence`: a recency-weighted sum of each pixel's past event bins,
  repeated for every future bin;
- `event_frame`: whether the pixel fired at all in the past window, repeated
  for every future bin.

## Protocol

1. Write, for every experiment:
   - `outputs/<method>/dev/<experiment>.npz` with key `probs`, shape
     `[400, 6, 48, 48]`;
   - `outputs/<method>/test/<experiment>.npz` with key `probs`, shape
     `[800, 6, 48, 48]`, using the inputs from `data/event_data.load_inputs`.
   
   Also write `outputs/<method>/weights.pt` or `weights.npz` holding every
   trained value (an empty `weights.npz` if there are none).
   `data/event_data.save_predictions` writes prediction files in the right
   format.
2. `bash scripts/evaluate_train.sh` (no arguments) scores every method
   directory on the dev slice and writes `scoring/scores_train.json`.
   `scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`.
3. `bash scripts/evaluate_test.sh` (no arguments) scores every method
   directory on the hidden test and writes `scoring/scores_test.json`. It
   runs in a separate job with `eval/test/` present. Only these numbers are
   ranked.

`bash scripts/reproduce.sh` regenerates the reference results: both
baselines and the reference method, then both evaluators.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
