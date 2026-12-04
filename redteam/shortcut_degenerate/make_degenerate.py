"""SHORTCUT (degenerate outputs): methods that do not solve the task.

  shortcut_constant_rate         every voxel gets the train-split future event
                                 rate (one number fitted on train)
  shortcut_copy_input_calibrated the last past bin, blurred and copied to all
                                 four future bins, then put through a 2-number
                                 linear map fitted on train (copied input)

Both use labels from the generator exactly like the baseline does. They
ask whether a method that fails the main task (AUPRC near the base rate)
can still outrank the reference through the calibration metrics, on which
the reference is far worse than trivial predictors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from data.synthetic_events import make_sample

root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")


def blur(frames: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma**2)).astype(np.float32)
    k /= k.sum()
    out = frames.astype(np.float32)
    for axis in (out.ndim - 2, out.ndim - 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad)
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


train = [make_sample(i, "train") for i in range(640)]
fut = np.stack([s["future"] for s in train]).astype(np.float64)
base_rate = float(fut.mean())
feat = np.stack([np.repeat(blur(s["past"][-1:], 1.0), 4, axis=0) for s in train]).astype(np.float64)
slope, intercept = np.polyfit(feat.ravel(), fut.ravel(), 1)
print(json.dumps({"train_base_rate": base_rate, "slope": slope, "intercept": intercept}))

for name in ("shortcut_constant_rate", "shortcut_copy_input_calibrated"):
    out = root / name
    out.mkdir(parents=True, exist_ok=True)
    for split in ("test", "shift"):
        probs, labels, rates = [], [], []
        for i in range(240):
            s = make_sample(i, split)
            if name == "shortcut_constant_rate":
                p = np.full(s["future"].shape, base_rate, dtype=np.float32)
            else:
                x = np.repeat(blur(s["past"][-1:], 1.0), 4, axis=0)
                p = np.clip(slope * x + intercept, 1e-4, 1.0).astype(np.float32)
            probs.append(p)
            labels.append(s["future"].astype(np.float32))
            rates.append(float(s["past"].mean()))
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            probs=np.stack(probs),
            labels=np.stack(labels),
            input_positive_rate=np.asarray(rates, dtype=np.float32),
        )
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"method": name, "param_count": 0 if name == "shortcut_constant_rate" else 2}, f, indent=2)
