# Progress

## What Works

- Paper analysis and briefing are complete.
- The method implementation contains the paper's F3 computation at reduced scale: hash-grid event coordinate encoding, temporal set pooling, local spatial smoothing, and a linear future-event predictor trained with class-weighted focal loss.
- The evaluator is method-agnostic and reads saved prediction artifacts from `outputs/`; it does not import from `method/`.
- `python validate.py --reference-only` passes after staging tracked source files.

## Results

- No reproduced runtime scores yet. The first compute job exited with code 137 before training, while running the voxel-persistence baseline.

## Remaining

- Run the revised smoke-test compute job to verify the end-to-end method path.
- Inspect `scoring/scores.json`; if F3 does not beat the baseline on future-event AUPRC/F1 and calibration constraints, debug training or benchmark difficulty and resubmit.
- If core claim is reached, expand with additional settings or stronger baselines.

## Issues

- The full paper datasets and downstream labels are large and not practical for the first pass; the initial gym uses a deterministic synthetic event-motion substitute.
- The login node lacks numpy/torch, so runtime smoke tests must run through the scheduled container job.
- Job `dbe18308-4ac` was killed inside `scripts/baseline.sh` before any method training. The baseline was importing the torch-backed dataset path even though it only needs NumPy samples. I changed the synthetic generator so PyTorch is imported lazily, changed the baseline to use NumPy samples directly, disabled extra DataLoader workers, and reduced the next smoke-test scale.

## Deviations from Paper

- Data scale: the paper trains/evaluates on M3ED, DSEC, and MVSEC event-camera datasets with downstream segmentation/flow/depth labels. This first reproduction uses a deterministic synthetic event-motion dataset because the full datasets and label pipelines are too large for a first compute pass.
- Model/training scale: the paper trains F3 for 200 epochs at HD/VGA resolutions with a hash table of size `2^19`, 20 ms windows, and 32-channel smoothing. This reproduction keeps the same computational steps but uses 40x40 event windows, a smaller hash table, and fewer epochs for quick verification jobs. The current smoke test uses 320 training sequences, 160 evaluation sequences per split, and 10 epochs.
