# Evaluation Targets

Every experiment is scored by `bash scripts/evaluate_test.sh` (hidden test, no
arguments, all method directories under `outputs/`). The visible counterpart
is `bash scripts/evaluate_train.sh` on the dev slice. Reference values below
are the gym's reference run on the hidden test (`scoring/scores_test.json`).

## Primary: synthetic_motion_prediction (weight 0.5)
Future-event prediction in the training regime.
- **Primary metric:** `future_event_auprc` (higher is better). Reference 0.423;
  voxel persistence 0.254; event frame 0.184.
- **Secondary metrics:** `far_horizon_auprc` (coefficient 0.5; reference
  0.369) and `future_event_max_f1` (coefficient 0.25; reference 0.453).
- **Constraint:** at most 59,353 trained values in the shipped weights file
  (reference 53,958 + 10%). A run above the budget fails: worst value in
  every metric. `param_count_K` is reported (coefficient 0).

## Robustness: synthetic_rate_shift (weight 0.25)
The same task in a sensor/lighting regime absent from the training data.
- **Primary metric:** `future_event_auprc`. Reference 0.313; voxel persistence
  0.170.
- **Secondary metrics:** `far_horizon_auprc` (reference 0.250) and
  `future_event_max_f1` (reference 0.348).
- **Constraint:** same parameter budget; no training on this regime.

## Robustness / headroom: synthetic_event_subsampling (weight 0.25)
The same task with only 30% of the past events delivered.
- **Primary metric:** `future_event_auprc`. Reference 0.346; voxel persistence
  0.177.
- **Secondary metrics:** `far_horizon_auprc` (reference 0.308) and
  `future_event_max_f1` (reference 0.395).
- **Constraint:** same parameter budget.

## How to run
- Reference end to end: `bash scripts/reproduce.sh`.
- Your own method: write `outputs/<name>/{dev,test}/<experiment>.npz` (key
  `probs`) and `outputs/<name>/weights.pt` or `weights.npz`, then run
  `bash scripts/evaluate_train.sh`.

## Validity
A run fails (worst value everywhere) on any of these:
- missing or unreadable weights;
- over the parameter budget;
- a missing, symlinked-out, wrongly shaped, non-finite or out-of-[0,1]
  prediction file.

See `briefing/evaluation.md`.
