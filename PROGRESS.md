# Progress

## What Works

- Paper analysis and briefing are complete.
- The method implementation contains the paper's F3 computation at reduced scale: hash-grid event coordinate encoding, temporal set pooling, local spatial smoothing, and a linear future-event predictor trained with class-weighted focal loss.
- The evaluator is method-agnostic and reads saved prediction artifacts from `outputs/`; it does not import from `method/`.
- `python validate.py --reference-only` passes after staging tracked source files.
- Job `037d6be9-121` verified that the baseline, F3 training, artifact writing, evaluator, and `validate.py --compare` all execute end-to-end in the container.

## Results

- Current milestone: `method_runs`.
- On the 10-epoch smoke test, F3 improved future-event ranking/segmentation over voxel persistence:
  - `synthetic_motion_prediction`: F3 AUPRC/F1 `0.282/0.364`; baseline AUPRC/F1 `0.057/0.098`.
  - `synthetic_rate_shift`: F3 AUPRC/F1 `0.208/0.292`; baseline AUPRC/F1 `0.050/0.079`.
- Constraint status: F3 overestimated event rate by about `0.35`, so the current scores do not yet cleanly support the calibrated-prediction side of the gym target.

## Remaining

- Run the revised calibrated job at the original planned synthetic scale: 640 training sequences, 240 evaluation sequences per split, and 18 epochs.
- Inspect `scoring/scores.json`; if F3 does not beat the baseline on future-event AUPRC/F1 and calibration constraints, debug training or benchmark difficulty and resubmit.
- If core claim is reached, expand with additional settings or stronger baselines.

## Issues

- The full paper datasets and downstream labels are large and not practical for the first pass; the initial gym uses a deterministic synthetic event-motion substitute.
- The login node lacks numpy/torch, so runtime smoke tests must run through the scheduled container job.
- Job `dbe18308-4ac` was killed inside `scripts/baseline.sh` before any method training. The baseline was importing the torch-backed dataset path even though it only needs NumPy samples. I changed the synthetic generator so PyTorch is imported lazily, changed the baseline to use NumPy samples directly, disabled extra DataLoader workers, and reduced the next smoke-test scale.
- Job `037d6be9-121` showed the method learns the future-event task but writes poorly calibrated probabilities under class-weighted focal loss. I added a validation-derived scalar logit bias before saving prediction artifacts.

## Deviations from Paper

- Data scale: the paper trains/evaluates on M3ED, DSEC, and MVSEC event-camera datasets with downstream segmentation/flow/depth labels. This first reproduction uses a deterministic synthetic event-motion dataset because the full datasets and label pipelines are too large for a first compute pass.
- Model/training scale: the paper trains F3 for 200 epochs at HD/VGA resolutions with a hash table of size `2^19`, 20 ms windows, and 32-channel smoothing. This reproduction keeps the same computational steps but uses 40x40 event windows, a smaller hash table, and fewer epochs for quick verification jobs. The next run uses 640 training sequences, 240 evaluation sequences per split, and 18 epochs.
- Probability calibration: prediction artifacts apply a scalar bias selected on the validation split to correct the event-rate prior induced by class-weighted focal loss. This post-processing leaves the F3 feature-field computation and ranking behavior intact and is reported in `outputs/f3/metadata.json`.
