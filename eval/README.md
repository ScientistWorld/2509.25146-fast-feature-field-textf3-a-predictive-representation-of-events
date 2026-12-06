# Evaluation

Two independent evaluators, with the same metrics and validity rules. They
share no code with each other and import nothing from `method/`:

| script (no arguments) | module | scores | writes |
|---|---|---|---|
| `scripts/evaluate_train.sh` (and `scripts/evaluate.sh`) | `eval/train/evaluate_predictions.py` | `outputs/<method>/dev/<experiment>.npz` against the futures in `data/events/dev_<experiment>.npz` | `scoring/scores_train.json` (`scores.json`) |
| `scripts/evaluate_test.sh` | `eval/test/evaluate_predictions.py` | `outputs/<method>/test/<experiment>.npz` against the hidden futures in `eval/test/answers/` | `scoring/scores_test.json` |

Each evaluator scores **every** directory under `outputs/`. The output file is
deleted before scoring, so a crash cannot leave stale numbers behind. A broken
submission fails only its own run (worst value in every metric) and does not
stop the evaluation.

## Artifact contract

Per method directory `outputs/<method>/`:
- `dev/<experiment>.npz` and `test/<experiment>.npz`, for the three
  experiments `synthetic_motion_prediction`, `synthetic_rate_shift` and
  `synthetic_event_subsampling`. Each holds one array `probs` of shape
  `[N, 6, 48, 48]`, with N = 400 (dev) or 800 (test), finite, inside [0, 1].
- `weights.pt` or `weights.npz`: every trained value of the method (an empty
  `weights.npz` if there is none).

Only `probs` and the size of the weights file are read. Ground truth, test
size, metrics and the parameter budget (59,353 values) are fixed by the
evaluator. The metrics and failure rules are described in
`briefing/evaluation.md`.

## Hidden test

`eval/test/` is present only when the hidden test runs. It holds:
- the answers;
- the evaluator;
- `world.py`, the event-camera simulator behind every dataset file;
- `build_world.py`, which wrote `data/events/` and `eval/test/answers/`
  (`python -m eval.test.build_world --check` verifies that they are
  reproducible).
