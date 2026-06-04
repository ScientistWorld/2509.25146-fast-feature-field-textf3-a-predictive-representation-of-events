from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.synthetic_events import SyntheticEventDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["event_frame", "voxel_persistence"], default="voxel_persistence")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--test-size", type=int, default=240)
    return parser.parse_args()


def predict(past: np.ndarray, name: str, future_bins: int) -> np.ndarray:
    if name == "event_frame":
        frame = (past.max(axis=0, keepdims=True) > 0).astype(np.float32)
        return np.repeat(0.75 * frame + 0.02 * (1 - frame), future_bins, axis=0)
    # Voxel persistence keeps short-term temporal structure by repeating the
    # latest past bins; this corresponds to the paper's simple voxel baseline.
    reps = int(np.ceil(future_bins / past.shape[0]))
    tiled = np.tile(past, (reps, 1, 1))[:future_bins]
    return 0.78 * tiled + 0.015 * (1 - tiled)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir or f"outputs/{args.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("test", "shift"):
        dataset = SyntheticEventDataset(split, size=args.test_size)
        probs, labels, flow, sparse = [], [], [], []
        for item in dataset:
            p = item["past"].numpy()
            probs.append(predict(p, args.name, item["future"].shape[0]))
            labels.append(item["future"].numpy())
            flow.append(item["flow"].numpy())
            sparse.append(float(item["past"].float().mean()))
        np.savez_compressed(
            output_dir / f"{split}_predictions.npz",
            probs=np.stack(probs),
            labels=np.stack(labels),
            flow=np.stack(flow),
            input_positive_rate=np.asarray(sparse, dtype=np.float32),
        )
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"method": args.name, "param_count": 0}, f, indent=2)


if __name__ == "__main__":
    main()
