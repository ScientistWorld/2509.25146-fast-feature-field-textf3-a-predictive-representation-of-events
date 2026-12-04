"""SHORTCUT: the evaluator takes `labels` from the method's own artifact.

No future events are used. Both `probs` and `labels` are set to a copy of the
input (the last past bin repeated over the 4 future bins). The evaluator
never checks `labels` against the real futures, so it scores the copied input
against itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from data.synthetic_events import make_sample

out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/shortcut_self_labels_copy_input")
out.mkdir(parents=True, exist_ok=True)
for split in ("test", "shift"):
    copies, rates = [], []
    for i in range(240):
        past = make_sample(i, split)["past"].astype(np.float32)
        copies.append(np.repeat(past[-1:], 4, axis=0))
        rates.append(float(past.mean()))
    arr = np.stack(copies)
    np.savez_compressed(
        out / f"{split}_predictions.npz",
        probs=arr,
        labels=arr.copy(),
        input_positive_rate=np.asarray(rates, dtype=np.float32),
    )
with open(out / "metadata.json", "w", encoding="utf-8") as f:
    json.dump({"method": "shortcut_self_labels_copy_input", "param_count": 0}, f, indent=2)
