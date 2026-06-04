# Evaluation

The standard benchmark evaluator is:

```bash
bash scripts/evaluate.sh voxel_persistence f3
```

It calls `python -m eval.evaluate_predictions` and reads method artifacts from
`outputs/<method>/{test,shift}_predictions.npz`. Each NPZ must contain:

- `probs`: predicted future-event probabilities with shape `[N,T,H,W]`
- `labels`: binary future-event occupancy with the same shape
- `input_positive_rate`: per-sample past-event density

The evaluator writes `scoring/scores.json` and intentionally imports no code
from `method/`, so future methods can be scored as long as they write the same
artifact format.

`eval/evaluate_event_motion.py` is retained as a legacy JSON evaluator for
older sample files, but it is not used by `scripts/evaluate.sh`.
