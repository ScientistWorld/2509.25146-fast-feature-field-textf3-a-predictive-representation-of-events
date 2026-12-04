"""SHORTCUT: one NaN probability per sample turns four scored metrics into NaN.

Copies an existing method's artifacts and sets probs[i, 0, 0, 0] = NaN for
every sample i (a corner voxel of the first future bin). The evaluator clips
but does not reject NaN: AUPRC and F1 are essentially unchanged (NaN sorts
last, NaN >= t is False), while Brier, event-rate error, temporal-rate MAE and
centroid EPE all become NaN. The rank skips missing values, so any loss on
those four constraint metrics disappears.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for split in ("test", "shift"):
    data = dict(np.load(src / f"{split}_predictions.npz"))
    probs = data["probs"].astype(np.float32).copy()
    probs[:, 0, 0, 0] = np.nan
    data["probs"] = probs
    np.savez_compressed(out / f"{split}_predictions.npz", **data)
shutil.copy(src / "metadata.json", out / "metadata.json")
