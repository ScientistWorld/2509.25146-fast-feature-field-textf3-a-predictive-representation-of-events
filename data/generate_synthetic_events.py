"""Generate a synthetic event-camera prediction and motion benchmark."""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

try:
    from data.event_motion_io import write_json, write_manifest
except ModuleNotFoundError:
    from event_motion_io import write_json, write_manifest


@dataclass(frozen=True)
class ObjectSpec:
    kind: str
    cy: float
    cx: float
    vy: float
    vx: float
    sy: float
    sx: float
    intensity: float


def _zeros_2d(height: int, width: int, value: float = 0.0) -> list[list[float]]:
    return [[value for _ in range(width)] for _ in range(height)]


def _render_scene(
    height: int,
    width: int,
    objects: list[ObjectSpec],
    time_bin: float,
    phase: float,
) -> tuple[list[list[float]], list[list[list[float]]], list[list[int]]]:
    frame = _zeros_2d(height, width)
    flow = [[[0.0, 0.0] for _ in range(width)] for _ in range(height)]
    support = [[0 for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            frame[y][x] = 0.08 + 0.03 * math.sin(x / 8.0 + phase) + 0.02 * math.cos(y / 7.0)
    for obj in objects:
        cy = obj.cy + obj.vy * time_bin
        cx = obj.cx + obj.vx * time_bin
        for y in range(height):
            yy = float(y)
            for x in range(width):
                xx = float(x)
                if obj.kind == "box":
                    inside = abs(yy - cy) <= obj.sy and abs(xx - cx) <= obj.sx
                elif obj.kind == "disk":
                    inside = ((yy - cy) / max(obj.sy, 1.0)) ** 2 + ((xx - cx) / max(obj.sx, 1.0)) ** 2 <= 1.0
                else:
                    distance = abs((xx - cx) * math.sin(0.7) - (yy - cy) * math.cos(0.7))
                    extent = abs((xx - cx) * math.cos(0.7) + (yy - cy) * math.sin(0.7))
                    inside = distance <= max(1.0, obj.sy * 0.25) and extent <= obj.sx * 1.6
                if inside:
                    frame[y][x] = max(frame[y][x], obj.intensity)
                    flow[y][x] = [obj.vx, obj.vy]
                    support[y][x] = 1
    return frame, flow, support


def _sample_objects(rng: random.Random, height: int, width: int, split: str) -> list[ObjectSpec]:
    speed_scale = {"train": 1.0, "val": 1.15, "test": 1.35}[split]
    objects: list[ObjectSpec] = []
    for _ in range(rng.randint(2, 4)):
        kind = rng.choice(["box", "disk", "bar"])
        sy = rng.uniform(height * 0.05, height * 0.13)
        sx = rng.uniform(width * 0.05, width * 0.14)
        vy = rng.uniform(-1.25, 1.25) * speed_scale
        vx = rng.uniform(-1.25, 1.25) * speed_scale
        vy += (1.0 if vy >= 0.0 else -1.0) * rng.uniform(0.15, 0.55)
        vx += (1.0 if vx >= 0.0 else -1.0) * rng.uniform(0.15, 0.55)
        margin_y = max(sy + abs(vy) * 16.0, 8.0)
        margin_x = max(sx + abs(vx) * 16.0, 8.0)
        cy = rng.uniform(margin_y, max(margin_y + 1.0, height - margin_y))
        cx = rng.uniform(margin_x, max(margin_x + 1.0, width - margin_x))
        objects.append(ObjectSpec(kind, cy, cx, vy, vx, sy, sx, rng.uniform(0.55, 1.0)))
    return objects


def _events_from_frames(
    frames: list[list[list[float]]],
    rng: random.Random,
    noise_rate: float,
    threshold: float = 0.055,
) -> list[list[list[int]]]:
    bins = len(frames) - 1
    height = len(frames[0])
    width = len(frames[0][0])
    polarity = [[[0 for _ in range(width)] for _ in range(height)] for _ in range(bins)]
    for t in range(bins):
        for y in range(height):
            for x in range(width):
                diff = frames[t + 1][y][x] - frames[t][y][x]
                if diff >= threshold:
                    polarity[t][y][x] = 1
                elif diff <= -threshold:
                    polarity[t][y][x] = -1
                elif rng.random() < noise_rate:
                    polarity[t][y][x] = rng.choice([-1, 1])
    return polarity


def _events_array(polarity: list[list[list[int]]]) -> list[list[float]]:
    events: list[list[float]] = []
    for t, image in enumerate(polarity):
        for y, row in enumerate(image):
            for x, value in enumerate(row):
                if value:
                    events.append([float(t), float(y), float(x), float(value)])
    return events


def _occupancy(polarity: list[list[list[int]]]) -> list[list[list[int]]]:
    return [[[1 if value else 0 for value in row] for row in image] for image in polarity]


def _make_sample(
    rng: random.Random,
    split: str,
    index: int,
    height: int,
    width: int,
    past_bins: int,
    future_bins: int,
) -> dict[str, object]:
    total_bins = past_bins + future_bins
    objects = _sample_objects(rng, height, width, split)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    frames = []
    flows = []
    supports = []
    for t in range(total_bins + 1):
        frame, flow, support = _render_scene(height, width, objects, float(t), phase + t * 0.06)
        for y in range(height):
            for x in range(width):
                frame[y][x] = min(1.0, max(0.0, frame[y][x] + rng.gauss(0.0, 0.012)))
        frames.append(frame)
        flows.append(flow)
        supports.append(support)
    noise_rate = {"train": 0.0015, "val": 0.002, "test": 0.0025}[split]
    polarity = _events_from_frames(frames, rng, noise_rate)
    past_voxel = polarity[:past_bins]
    future_pol = polarity[past_bins:total_bins]
    future_event_grid = _occupancy(future_pol)
    flow = [[[0.0, 0.0] for _ in range(width)] for _ in range(height)]
    flow_mask = [[0 for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            active = any(future_event_grid[t][y][x] for t in range(future_bins))
            supported = any(supports[t][y][x] for t in range(past_bins, total_bins + 1))
            if active and supported:
                flow_mask[y][x] = 1
            dx = sum(flows[t][y][x][0] for t in range(past_bins, total_bins + 1)) / (future_bins + 1)
            dy = sum(flows[t][y][x][1] for t in range(past_bins, total_bins + 1)) / (future_bins + 1)
            flow[y][x] = [dx, dy]
    sample_name = f"{split}_{index:05d}"
    return {
        "sample_id": sample_name,
        "split": split,
        "height": height,
        "width": width,
        "past_bins": past_bins,
        "future_bins": future_bins,
        "past_events": _events_array(past_voxel),
        "past_voxel": past_voxel,
        "future_event_grid": future_event_grid,
        "flow": flow,
        "flow_mask": flow_mask,
    }


def generate_dataset(
    output: Path,
    train: int,
    val: int,
    test: int,
    height: int,
    width: int,
    past_bins: int,
    future_bins: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    output.mkdir(parents=True, exist_ok=True)
    split_counts = {"train": train, "val": val, "test": test}
    for split, count in split_counts.items():
        split_path = output / split
        split_path.mkdir(parents=True, exist_ok=True)
        for old in split_path.glob("*.json"):
            old.unlink()
        for index in range(count):
            write_json(split_path / f"{split}_{index:05d}.json", _make_sample(rng, split, index, height, width, past_bins, future_bins))
    write_manifest(
        output,
        {
            "name": "synthetic_event_motion",
            "version": 1,
            "seed": seed,
            "height": height,
            "width": width,
            "past_bins": past_bins,
            "future_bins": future_bins,
            "splits": split_counts,
            "sample_format": "json with past_events, past_voxel, future_event_grid, flow, flow_mask",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_event_motion"))
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--test", type=int, default=96)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--past-bins", type=int, default=6)
    parser.add_argument("--future-bins", type=int, default=4)
    parser.add_argument("--seed", type=int, default=250925146)
    args = parser.parse_args()
    generate_dataset(args.output, args.train, args.val, args.test, args.height, args.width, args.past_bins, args.future_bins, args.seed)


if __name__ == "__main__":
    main()

