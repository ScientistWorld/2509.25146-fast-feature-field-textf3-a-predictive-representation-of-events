# Train/Test Evaluation Design Notes

## Checks performed
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train invokes `eval/train/` and writes `scoring/scores_train.json`; test invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked that neither split script hardcodes a default method name. Both score explicit method arguments or discover method output directories.
- Checked `eval/train/` and `eval/test/` for cross-imports and shared helpers inside either split. The split evaluators are duplicated and independent.
- Checked that evaluators consume saved prediction artifacts under `outputs/<method>/` and do not import from `method/`.
- Checked for forbidden paper-agreement metric names and formulas in `scoring/reference.json`; none were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts and parsed `scoring/reference.json` as JSON. No experiments were run.

## Changes made
- Added `temporal_rate_mae` to both `eval/train/evaluate_predictions.py` and `eval/test/evaluate_predictions.py`. This measures per-sample, per-future-bin event-rate error, making it harder to game the score by matching only the global event density while putting activity in the wrong future time bins.
- Added explicit `"slice": "train"` and `"slice": "test"` markers to the emitted score files and per-experiment score objects, so copy-paste or stale-artifact failures are easier to detect.
- Completed all metric entries in `scoring/reference.json` with required `higher_is_better`, `coefficient`, and `description` fields.
- Added `temporal_rate_mae` as a negative constraint metric in both existing experiments. No new experiments were created, and paper/reference result values were not edited.

## Runtime concerns for the next iteration
- The train/test split is a deterministic half-split over existing `test_predictions.npz` and `shift_predictions.npz` artifacts. This is lightweight and method-connected, but the runner should confirm the sample counts are large enough that half-slice metrics are not noisy.
- The new `temporal_rate_mae` should be checked for saturation. If most methods get nearly identical values, it should be reweighted or replaced with a sharper temporal-structure metric.
- Existing reference result entries do not include `temporal_rate_mae` because this iteration did not run evaluators or alter result numbers. The next runner should regenerate train/test score files and decide whether the aggregate scoring tool needs reference result backfill.
- The external paper markdown path supplied in the prompt was not present on disk, so metric-choice review used the existing workspace documentation and evaluator/source context.
