"""Lightweight synthetic event-window data for F3 smoke experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass
class SyntheticEventConfig:
    num_samples: int = 128
    height: int = 32
    width: int = 48
    past_bins: int = 8
    future_bins: int = 8
    objects: int = 4
    noise_events: int = 12
    seed: int = 7


class SyntheticMovingEvents(Dataset):
    """Sparse events from small moving points with future voxel targets."""

    def __init__(self, config: SyntheticEventConfig) -> None:
        self.config = config

    def __len__(self) -> int:
        return self.config.num_samples

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        cfg = self.config
        gen = torch.Generator().manual_seed(cfg.seed + index)
        past = []
        future = torch.zeros(cfg.future_bins, cfg.height, cfg.width)

        for _ in range(cfg.objects):
            y0 = torch.randint(2, cfg.height - 2, (1,), generator=gen).item()
            x0 = torch.randint(2, cfg.width - 2, (1,), generator=gen).item()
            vy = torch.randint(-1, 2, (1,), generator=gen).item()
            vx = torch.randint(-2, 3, (1,), generator=gen).item()
            if vy == 0 and vx == 0:
                vx = 1

            for t in range(-cfg.past_bins, cfg.future_bins):
                y = int(round(y0 + vy * (t / max(cfg.future_bins, 1))))
                x = int(round(x0 + vx * (t / max(cfg.future_bins, 1))))
                y = max(0, min(cfg.height - 1, y))
                x = max(0, min(cfg.width - 1, x))
                if t < 0:
                    past_time = (t + cfg.past_bins + 0.5) / cfg.past_bins
                    past.append([past_time, y, x])
                else:
                    future[t, y, x] = 1.0

        for _ in range(cfg.noise_events):
            t = torch.rand((), generator=gen).item()
            y = torch.randint(0, cfg.height, (1,), generator=gen).item()
            x = torch.randint(0, cfg.width, (1,), generator=gen).item()
            past.append([t, y, x])

        events = torch.tensor(past, dtype=torch.float32)
        if events.numel() == 0:
            events = torch.empty(0, 3, dtype=torch.float32)
        order = torch.argsort(events[:, 0]) if events.numel() else torch.empty(0, dtype=torch.long)
        return {"events": events[order], "target": future}


def collate_event_windows(batch: list[Dict[str, Tensor]]) -> Dict[str, Tensor]:
    events = []
    targets = []
    for batch_index, sample in enumerate(batch):
        sample_events = sample["events"]
        if sample_events.numel():
            prefix = torch.full((sample_events.shape[0], 1), float(batch_index))
            events.append(torch.cat([prefix, sample_events], dim=1))
        targets.append(sample["target"])

    event_tensor = torch.cat(events, dim=0) if events else torch.empty(0, 4)
    return {"events": event_tensor, "target": torch.stack(targets, dim=0)}


def probability_summary(probs: Tensor, targets: Tensor) -> Dict[str, float]:
    pred_events = probs > 0.5
    target_events = targets > 0.5
    true_positive = (pred_events & target_events).sum().item()
    false_positive = (pred_events & ~target_events).sum().item()
    false_negative = (~pred_events & target_events).sum().item()
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    mse = torch.mean((probs - targets) ** 2).item()
    return {"precision": precision, "recall": recall, "mse": mse, "target_density": targets.mean().item()}
