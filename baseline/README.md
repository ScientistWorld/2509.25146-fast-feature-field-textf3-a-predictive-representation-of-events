# Non-learned baselines

`baseline/run_baseline.py` writes the same artifacts as any method (dev and
test predictions for the three experiments, plus an empty `weights.npz`):

- `voxel_persistence`: every future bin gets a recency-weighted sum of the
  pixel's past event bins. This is the event voxel grid (V3, Eq. 9) used
  directly as a predictor.
- `event_frame`: every future bin gets the past event frame (whether the pixel
  fired at all in the past window, I3-style).

```bash
bash scripts/baseline.sh voxel_persistence
bash scripts/baseline.sh event_frame
```
