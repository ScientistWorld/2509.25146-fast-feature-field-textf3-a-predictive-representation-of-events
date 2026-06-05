# Event Frame/Voxel Baseline

Run the scored voxel-persistence baseline:

```bash
python -m baseline.run_baseline --name voxel_persistence
bash scripts/evaluate.sh voxel_persistence
```

The baseline writes `outputs/voxel_persistence/{test,shift}_predictions.npz`
plus `metadata.json`. It predicts future event occupancy by repeating recent
past event voxels, matching the paper's simple voxel-grid baseline family at
the reduced benchmark scale.

`event_frame` is also available in `baseline.run_baseline` for quick ablations,
but the standard reproduction uses `voxel_persistence`.
