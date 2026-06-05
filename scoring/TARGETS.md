# Evaluation Targets

## Primary: synthetic_motion_prediction
Tests whether a representation built from past sparse events predicts future event occupancy on the standard synthetic event-motion split.
- **Metric**: `future_event_auprc` (higher is better)
- **Constraint metrics**: `brier_score`, `event_rate_abs_error`, `temporal_rate_mae`, `centroid_epe_px`, and `param_count_K` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, or write `outputs/<method>/test_predictions.npz` and run `bash scripts/evaluate.sh <method>`

## Constraint: synthetic_rate_shift
Tests whether future-event prediction remains calibrated when the held-out split has faster motion and changed event statistics.
- **Metric**: `future_event_auprc` (higher is better)
- **Constraint metrics**: `brier_score`, `event_rate_abs_error`, `temporal_rate_mae`, `centroid_epe_px`, and `param_count_K` (lower is better)
- **Run**: `bash scripts/reproduce.sh`, or write `outputs/<method>/shift_predictions.npz` and run `bash scripts/evaluate.sh <method>`
