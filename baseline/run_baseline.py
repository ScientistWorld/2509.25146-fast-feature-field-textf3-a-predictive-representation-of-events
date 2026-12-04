"""Non-learned baselines that predict future events from past events only.

voxel_persistence  every future bin gets a recency-weighted sum of the past
                   event voxels at the same pixel (the event voxel grid V3 of
                   Eq. 9 used directly as a predictor: "events keep firing where
                   they fired recently").
event_frame        every future bin gets the past event frame (pixel fired at
                   least once in the past window), I3-style, ignoring time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import event_data

RECENCY = np.array([0.1, 0.2, 0.35, 0.55, 0.8, 1.0], dtype=np.float32)


def predict(past: np.ndarray, name: str) -> np.ndarray:
    past = past.astype(np.float32)
    if name == "event_frame":
        score = past.max(axis=1)
    else:
        score = np.tensordot(past, RECENCY / RECENCY.sum(), axes=([1], [0]))
    score = 0.02 + 0.96 * np.clip(score, 0.0, 1.0)
    return np.repeat(score[:, None], event_data.FUTURE_BINS, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["voxel_persistence", "event_frame"], default="voxel_persistence")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    out = Path(args.output_dir or f"outputs/{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    for slice_name in event_data.SLICES:
        for exp in event_data.EXPERIMENTS:
            event_data.save_predictions(out, slice_name, exp, predict(event_data.load_inputs(slice_name, exp), args.name))
    np.savez(out / "weights.npz")  # no trained parameters


if __name__ == "__main__":
    main()
