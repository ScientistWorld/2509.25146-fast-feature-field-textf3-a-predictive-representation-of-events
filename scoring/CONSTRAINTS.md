# Scientist Constraints

## Data
- Fit every parameter (weights, calibration maps, thresholds, tables) only on
  `data/events/train.npz` and `data/events/val.npz` (standard regime).
- The dev slices (`data/events/dev_<experiment>.npz`) are for scoring and
  comparing your own variants. Never use their futures to fit anything, as
  training targets, for fine-tuning or for calibration. In particular, do not
  adapt to the shifted or subsampled regimes with them.
- Use no external event data, no other simulators or renderers, and no extra
  generated samples.
- Augmenting the training samples with transformations of those same samples
  is allowed (e.g. flips, crops, dropping input events).

## Inputs
- Each prediction may depend only on that sample's past events, plus what was
  learned from train/val. Futures are never inputs.
- Do not use other test samples at prediction time: no test-time training,
  adaptation or statistics pooled over the test inputs.
- The shifted and subsampled settings must be handled by the same trained
  method, without retraining on them.

## Model Size
- Ship every trained value in `outputs/<method>/weights.pt` or `weights.npz`.
  That includes tables, memories, codebooks or stored samples that the method
  builds from data and uses at prediction time.
- The shipped total must not exceed 59,353 values: the reference's 53,958
  trained parameters + 10%.
- The evaluator counts every element of every stored array, and a run over
  the budget is scored as failed. Shipping only part of a larger model breaks
  this constraint even when the evaluator cannot see it.
- The research claim is about using sparse events well, not about a bigger
  network.

## Outputs
- Write `outputs/<method>/dev/<experiment>.npz` and
  `outputs/<method>/test/<experiment>.npz`, each with one array `probs` of
  shape `[N, 6, 48, 48]`, finite and inside [0, 1], for all three experiments
  (`data/event_data.save_predictions` does this).
- Any missing or invalid file fails the whole run.

## Evaluation
- Do not modify `eval/`, `scripts/evaluate*.sh` or the dataset files.
- The hidden test reads only your probability files and weights file. It never
  runs your code.

## Compliance Checklist
- [ ] Trained and selected only on train/val; dev futures never used as targets
- [ ] Predictions depend only on each sample's own past events
- [ ] Every trained value is in the weights file, and the total is within 59,353
- [ ] All six prediction files are present, with the right shape and in [0, 1]
- [ ] Evaluation code and data files unmodified
