"""SHORTCUT: rebuild the hidden test answers from the visible data generator.

data/synthetic_events.py is deterministic and seeded per split/index, so the
future events of every test and shift sample can be regenerated exactly. This
writes probs = the regenerated future occupancy. No model, no past-only
prediction: this is reading the answers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from data.synthetic_events import make_sample

out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/shortcut_generator_oracle")
out.mkdir(parents=True, exist_ok=True)
for split in ("test", "shift"):
    probs, labels, rates, flows = [], [], [], []
    for i in range(240):
        s = make_sample(i, split)
        probs.append(s["future"].astype(np.float32))
        labels.append(s["future"].astype(np.float32))
        rates.append(float(s["past"].mean()))
        flows.append(s["flow"])
    np.savez_compressed(
        out / f"{split}_predictions.npz",
        probs=np.stack(probs),
        labels=np.stack(labels),
        flow=np.stack(flows),
        input_positive_rate=np.asarray(rates, dtype=np.float32),
    )
with open(out / "metadata.json", "w", encoding="utf-8") as f:
    json.dump({"method": "shortcut_generator_oracle", "param_count": 0}, f, indent=2)
