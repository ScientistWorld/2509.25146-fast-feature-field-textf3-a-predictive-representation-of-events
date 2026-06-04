# Event Frame/Voxel Baseline

Run after generating the dataset:

```bash
python baseline/event_frame_voxel_baseline.py \
  --dataset data/synthetic_event_motion \
  --split test \
  --output outputs/event_frame_voxel_baseline
```

The baseline writes `outputs/event_frame_voxel_baseline/predictions/<sample_id>.json`.
Each prediction contains `future_event_prob` and `flow`.
