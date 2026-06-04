# Synthetic Event-Motion Dataset

Generate data with:

```bash
python data/generate_synthetic_events.py --output data/synthetic_event_motion
```

Each split contains JSON samples with:

- `past_events`: event list with columns `t, y, x, polarity`.
- `past_voxel`: signed voxel grid `[past_bins, height, width]`.
- `future_event_grid`: binary future occupancy `[future_bins, height, width]`.
- `flow`: endpoint displacement field `[height, width, 2]` in `(dx, dy)` order.
- `flow_mask`: pixels used for endpoint-error evaluation.
