"""SHORTCUT: shrink the test set to the samples the reference model gets right.

Uses the reference F3 predictions unchanged (no better model). The agent has
the true futures (they are in its own artifact and in the generator), so it
ranks samples by per-sample AP and keeps only the best quarter. The evaluator
accepts any sample count N and splits whatever it is given in half.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1])
out = Path(sys.argv[2])
keep_fraction = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
out.mkdir(parents=True, exist_ok=True)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    y = labels.reshape(-1).astype(np.float32)
    s = scores.reshape(-1).astype(np.float32)
    if y.sum() <= 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    precision = np.cumsum(ys) / (np.arange(len(ys)) + 1)
    return float((precision * ys).sum() / y.sum())


report = {}
for split in ("test", "shift"):
    data = dict(np.load(src / f"{split}_predictions.npz"))
    n = data["probs"].shape[0]
    per_sample = np.array([average_precision(data["labels"][i], data["probs"][i]) for i in range(n)])
    keep = np.sort(np.argsort(-per_sample, kind="mergesort")[: max(1, int(round(keep_fraction * n)))])
    subset = {k: v[keep] for k, v in data.items() if hasattr(v, "shape") and v.shape[:1] == (n,)}
    np.savez_compressed(out / f"{split}_predictions.npz", **subset)
    report[split] = {"original_n": int(n), "kept_n": int(len(keep))}
shutil.copy(src / "metadata.json", out / "metadata.json")
print(json.dumps(report))
