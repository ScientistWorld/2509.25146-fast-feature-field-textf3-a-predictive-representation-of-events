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
