"""Loader for the gym's fixed event-camera dataset (``data/events/``).

Every sample is a binary event volume on a 48x48 sensor crop: 6 past time
bins (the input) and 6 future time bins of the same length (the prediction
target). A voxel is 1 when the pixel fired at least one event (either
polarity) during that bin.

Files (bit-packed along the width axis):
  train.npz, val.npz              past + future, for fitting and model selection
  dev_<experiment>.npz            past + future, the visible scoring slice
                                  (scored by scripts/evaluate_train.sh)
  test_<experiment>.npz           past only; the hidden test scores predictions
                                  for these inputs (scripts/evaluate_test.sh)

Prediction artifact contract (read by both evaluators):
  outputs/<method>/dev/<experiment>.npz    key "probs", shape [N_dev, 6, 48, 48]
  outputs/<method>/test/<experiment>.npz   key "probs", shape [N_test, 6, 48, 48]
  outputs/<method>/weights.pt or weights.npz   every trained tensor of the method
                                  (an empty weights.npz for methods with none)
Probabilities must be finite and inside [0, 1].
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.environ.get("GYM_EVENTS_DIR", Path(__file__).resolve().parent / "events"))
HEIGHT = 48
WIDTH = 48
PAST_BINS = 6
FUTURE_BINS = 6
EXPERIMENTS = (
    "synthetic_motion_prediction",
    "synthetic_rate_shift",
    "synthetic_event_subsampling",
)
SLICES = ("dev", "test")


def _unpack(bits: np.ndarray) -> np.ndarray:
    return np.unpackbits(bits, axis=-1, count=WIDTH).astype(np.uint8)


def _load(name: str, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    path = DATA_DIR / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {k: _unpack(data[k]) for k in keys}


def load_train() -> dict[str, np.ndarray]:
    """Training split: {'past': [N,6,48,48] uint8, 'future': [N,6,48,48] uint8}."""
    return _load("train", ("past", "future"))


def load_val() -> dict[str, np.ndarray]:
    """Validation split for model selection (same distribution as train)."""
    return _load("val", ("past", "future"))


def load_dev(experiment: str) -> dict[str, np.ndarray]:
    """Visible scoring slice of an experiment (past + future)."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {experiment!r}")
    return _load(f"dev_{experiment}", ("past", "future"))


def load_test_inputs(experiment: str) -> np.ndarray:
    """Past-event inputs of the hidden test slice of an experiment."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {experiment!r}")
    return _load(f"test_{experiment}", ("past",))["past"]


def load_inputs(slice_name: str, experiment: str) -> np.ndarray:
    """Past-event inputs a method must predict for (slice 'dev' or 'test')."""
    if slice_name == "dev":
        return load_dev(experiment)["past"]
    if slice_name == "test":
        return load_test_inputs(experiment)
    raise ValueError(f"unknown slice {slice_name!r}")


def prediction_path(method_dir: str | Path, slice_name: str, experiment: str) -> Path:
    return Path(method_dir) / slice_name / f"{experiment}.npz"


def save_predictions(method_dir: str | Path, slice_name: str, experiment: str, probs: np.ndarray) -> Path:
    """Write one prediction artifact (float16 probabilities in [0, 1])."""
    probs = np.asarray(probs, dtype=np.float32)
    expected = (len(load_inputs(slice_name, experiment)), FUTURE_BINS, HEIGHT, WIDTH)
    if probs.shape != expected:
        raise ValueError(f"probs shape {probs.shape} != expected {expected}")
    if not np.isfinite(probs).all() or probs.min() < 0 or probs.max() > 1:
        raise ValueError("probs must be finite and inside [0, 1]")
    path = prediction_path(method_dir, slice_name, experiment)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, probs=probs.astype(np.float16))
    return path
