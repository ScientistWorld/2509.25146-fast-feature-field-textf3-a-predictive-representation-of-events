# Synthetic Event Dataset

The standard benchmark is generated deterministically on demand by
`data/synthetic_events.py`; no external files are required. The PyTorch dataset
used by `method/train_f3.py` and the NumPy sample generator used by
`baseline/run_baseline.py` share the same sample function and split seeds.

The standard splits are:

- `train`: 640 samples
- `val`: 160 samples
- `test`: 240 samples
- `shift`: 240 samples with faster motion statistics

Each sample contains:

- `past`: binary past event volume `[past_bins, height, width]`
- `future`: binary future event occupancy `[future_bins, height, width]`
- `flow`: mean latent line velocity, retained for analysis

The older JSON generator is kept for compatibility experiments:

```bash
python data/generate_synthetic_events.py --output data/synthetic_event_motion
```
