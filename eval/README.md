# Event-Motion Evaluation

Evaluate any method output with:

```bash
python eval/evaluate_event_motion.py \
  --dataset data/synthetic_event_motion \
  --split test \
  --outputs outputs/event_frame_voxel_baseline \
  --metrics-file outputs/metrics.json
```

Prediction JSON files may live either directly under the output directory or
under `predictions/`. Required event prediction keys are one of `future_event_prob`,
`future_event_logits`, or `future_event_grid`. Optional `flow` predictions are
scored with endpoint error on the dataset `flow_mask`.
