# Event-Camera Dataset

`data/events/` holds the gym's fixed dataset: binary event volumes from a
simulated 48x48 event sensor. Each sample has 12 equal time bins: 6 past
bins (the input) and 6 future bins (the prediction target). A voxel is 1 when
its pixel fired at least one event of either polarity during that bin.
Volumes are bit-packed along the width axis (`np.packbits(..., axis=-1)`).
`data/event_data.py` loads them.

| file | samples | arrays | use |
|---|---|---|---|
| `train.npz` | 10,000 | `past`, `future` | fitting (standard regime) |
| `val.npz` | 500 | `past`, `future` | model selection (standard regime) |
| `dev_synthetic_motion_prediction.npz` | 400 | `past`, `future` | visible scoring slice, standard regime |
| `dev_synthetic_rate_shift.npz` | 400 | `past`, `future` | visible scoring slice, shifted regime |
| `dev_synthetic_event_subsampling.npz` | 400 | `past`, `future` | visible scoring slice, 30% of past events kept |
| `test_<experiment>.npz` | 800 each | `past` | hidden-test inputs (futures are hidden) |

The files are tracked in git (about 24 MB) and need no download. They were
written once by the gym builder from a simulator that is not part of the
visible workspace, like a recorded dataset.

```python
from data import event_data
train = event_data.load_train()                       # {'past': [N,6,48,48] uint8, 'future': ...}
x = event_data.load_inputs("test", "synthetic_rate_shift")    # [800,6,48,48] uint8
event_data.save_predictions("outputs/mine", "test", "synthetic_rate_shift", probs)
```
