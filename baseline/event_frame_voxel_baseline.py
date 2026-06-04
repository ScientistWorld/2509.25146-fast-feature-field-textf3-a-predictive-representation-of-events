"""Event-frame and voxel-grid baseline for future event and flow prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from data.event_motion_io import list_samples, load_sample, sample_id, write_json
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from data.event_motion_io import list_samples, load_sample, sample_id, write_json


def _centroid(mask: list[list[int]]) -> tuple[float, float] | None:
    total = 0
    sum_y = 0.0
    sum_x = 0.0
    for y, row in enumerate(mask):
        for x, value in enumerate(row):
            if value:
                total += 1
                sum_y += y
                sum_x += x
    if total == 0:
        return None
    return sum_y / total, sum_x / total


def _any_time(voxel: list[list[list[int]]]) -> list[list[int]]:
    height = len(voxel[0])
    width = len(voxel[0][0])
    out = [[0 for _ in range(width)] for _ in range(height)]
    for image in voxel:
        for y in range(height):
            for x in range(width):
                if image[y][x]:
                    out[y][x] = 1
    return out


def estimate_velocity(past_voxel: list[list[list[int]]]) -> tuple[float, float]:
    midpoint = max(1, len(past_voxel) // 2)
    early = _centroid(_any_time(past_voxel[:midpoint]))
    late = _centroid(_any_time(past_voxel[midpoint:]))
    if early is None or late is None:
        return 0.0, 0.0
    elapsed = max(1.0, float(len(past_voxel) - midpoint))
    return (late[0] - early[0]) / elapsed, (late[1] - early[1]) / elapsed


def _shift(image: list[list[float]], dy: int, dx: int) -> list[list[float]]:
    height = len(image)
    width = len(image[0])
    out = [[0.0 for _ in range(width)] for _ in range(height)]
    for y in range(height):
        yy = y + dy
        if yy < 0 or yy >= height:
            continue
        for x in range(width):
            xx = x + dx
            if 0 <= xx < width:
                out[yy][xx] = image[y][x]
    return out


def predict_sample(sample: dict[str, object]) -> dict[str, object]:
    past_voxel = sample["past_voxel"]
    future_bins = int(sample["future_bins"])
    height = int(sample["height"])
    width = int(sample["width"])
    vy, vx = estimate_velocity(past_voxel)
    recent = past_voxel[-min(3, len(past_voxel)) :]
    any_frame = _any_time(past_voxel)
    recent_frame = _any_time(recent)
    prior = [[0.65 * recent_frame[y][x] + 0.35 * any_frame[y][x] for x in range(width)] for y in range(height)]
    probs = []
    for t in range(future_bins):
        shifted = _shift(prior, round(vy * (t + 1)), round(vx * (t + 1)))
        persistence = 0.72**t
        probs.append([[min(1.0, max(0.0, 0.03 + 0.78 * persistence * shifted[y][x])) for x in range(width)] for y in range(height)])
    flow = [[[0.0, 0.0] for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            if max(probs[t][y][x] for t in range(future_bins)) >= 0.35:
                flow[y][x] = [vx, vy]
    return {"future_event_prob": probs, "flow": flow}


def run_baseline(dataset: Path, split: str, output: Path) -> None:
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    sample_paths = list_samples(dataset, split)
    if not sample_paths:
        raise FileNotFoundError(f"No JSON samples found for split {split!r} under {dataset}")
    for path in sample_paths:
        sample = load_sample(path)
        write_json(prediction_dir / f"{sample_id(sample)}.json", predict_sample(sample))
    write_json(
        output / "manifest.json",
        {
            "name": "event_frame_voxel_baseline",
            "dataset": str(dataset),
            "split": split,
            "prediction_dir": "predictions",
            "sample_count": len(sample_paths),
            "prediction_keys": ["future_event_prob", "flow"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic_event_motion"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, default=Path("outputs/event_frame_voxel_baseline"))
    args = parser.parse_args()
    run_baseline(args.dataset, args.split, args.output)


if __name__ == "__main__":
    main()

