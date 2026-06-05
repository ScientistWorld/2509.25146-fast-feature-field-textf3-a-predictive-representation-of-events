# Scientist Constraints

## Data
Use only the deterministic synthetic event benchmark produced by `data/synthetic_events.py` with the provided train, validation, test, and shift splits. Do not add external event datasets, labels, rendered scenes, or additional generated samples beyond the configured split sizes when reporting the standard scores.

## Model Size
For the standard comparison, trainable parameters must not exceed the provided reference configuration by more than 10%. The research claim is about representation design for sparse events, not gains from using a much larger network.

## Inputs and Outputs
Methods may use only past event windows as input when predicting future event occupancy. They must write probability tensors to `outputs/<method>/{test,shift}_predictions.npz` with the same shape and semantics as the provided scripts.

## Evaluation
Do not modify `eval/` or `scripts/evaluate.sh` when reporting comparable scores. The evaluator must consume saved artifacts and must not import from `method/`.

## Compliance Checklist
- [ ] Used the provided synthetic event splits without extra training data
- [ ] Trainable parameter count is within the allowed size bound
- [ ] Predictions use only past events as input
- [ ] Output files follow the benchmark artifact format
- [ ] Evaluation code was not modified for the reported comparison
