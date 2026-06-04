"""Synthetic event-camera streams for the F3 reproduction.

The real paper evaluates on M3ED, DSEC, and MVSEC. Those datasets are large and
some labels are produced by external pipelines, so this gym uses a deterministic
scaled substitute: moving edge-like latent structures generate sparse binary
event volumes. The task remains non-trivial because the future events depend on
velocity and local structure, while the raw data are sparse and noisy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EventSpec:
    height: int = 40
    width: int = 40
    past_bins: int = 4
    future_bins: int = 4
    noise_rate: float = 0.006
    seed: int = 7

    @property
    def total_bins(self) -> int:
        return self.past_bins + self.future_bins


SPLIT_SIZES = {"train": 640, "val": 160, "test": 240, "shift": 240}


def _draw_line_event(volume: np.ndarray, t: int, cx: float, cy: float, angle: float) -> None:
    h, w = volume.shape[1:]
    yy, xx = np.mgrid[0:h, 0:w]
    dx = xx - cx
    dy = yy - cy
    normal = np.cos(angle) * dx + np.sin(angle) * dy
    tangent = -np.sin(angle) * dx + np.cos(angle) * dy
    mask = (np.abs(normal) < 0.65) & (np.abs(tangent) < 9.0)
    volume[t, mask] = 1.0


def make_sample(index: int, split: str, spec: EventSpec = EventSpec()) -> Dict[str, np.ndarray]:
    split_offset = {"train": 0, "val": 100_000, "test": 200_000, "shift": 300_000}[split]
    rng = np.random.default_rng(spec.seed + split_offset + index)
    h, w = spec.height, spec.width
    volume = np.zeros((spec.total_bins, h, w), dtype=np.float32)

    n_lines = int(rng.integers(2, 5))
    velocities = []
    for _ in range(n_lines):
        cx = float(rng.uniform(8, w - 8))
        cy = float(rng.uniform(8, h - 8))
        if split == "shift":
            vx = float(rng.uniform(-2.2, 2.2))
            vy = float(rng.uniform(-2.2, 2.2))
        else:
            vx = float(rng.uniform(-1.6, 1.6))
            vy = float(rng.uniform(-1.6, 1.6))
        if abs(vx) + abs(vy) < 0.8:
            vx += np.sign(vx + 1e-6) * 0.7
            vy += np.sign(vy + 1e-6) * 0.4
        angle = float(rng.uniform(0, np.pi))
        velocities.append((vx, vy))
        for t in range(spec.total_bins):
            wobble = 0.25 * np.sin(0.7 * t + angle)
            _draw_line_event(volume, t, cx + vx * t, cy + vy * t + wobble, angle)

    # Event-camera nuisance: sparse hot pixels/readout noise and occasional dropouts.
    noise = rng.random(volume.shape) < spec.noise_rate
    dropout = rng.random(volume.shape) < 0.02
    volume = np.logical_xor(volume > 0, noise).astype(np.float32)
    volume[dropout] = 0.0

    flow = np.asarray(velocities, dtype=np.float32).mean(axis=0)
    return {
        "past": volume[: spec.past_bins],
        "future": volume[spec.past_bins :],
        "flow": flow,
    }


class SyntheticEventDataset(Dataset):
    def __init__(self, split: str, spec: EventSpec = EventSpec(), size: int | None = None):
        if split not in SPLIT_SIZES:
            raise ValueError(f"unknown split {split!r}")
        self.split = split
        self.spec = spec
        self.size = SPLIT_SIZES[split] if size is None else size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = make_sample(index, self.split, self.spec)
        return {k: torch.from_numpy(v) for k, v in sample.items()}


def save_split_npz(path: str, split: str, spec: EventSpec = EventSpec(), size: int | None = None) -> None:
    dataset = SyntheticEventDataset(split, spec, size=size)
    past, future, flow = [], [], []
    for idx in range(len(dataset)):
        item = dataset[idx]
        past.append(item["past"].numpy())
        future.append(item["future"].numpy())
        flow.append(item["flow"].numpy())
    np.savez_compressed(path, past=np.stack(past), future=np.stack(future), flow=np.stack(flow))


def event_coordinates(past: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return flattened event coords (batch,t,y,x) and values for nonzero events."""
    coords = past.nonzero(as_tuple=False)
    values = past[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]]
    return coords, values
