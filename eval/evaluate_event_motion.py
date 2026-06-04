"""Evaluate future event prediction and optional flow artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

try:
    from data.event_motion_io import list_samples, load_json, load_sample, sample_id, write_json
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from data.event_motion_io import list_samples, load_json, load_sample, sample_id, write_json


def _prediction_path(output: Path, sid: str) -> Path:
    direct = output / f"{sid}.json"
    nested = output / "predictions" / f"{sid}.json"
    if direct.exists():
        return direct
    if nested.exists():
        return nested
    raise FileNotFoundError(f"Missing prediction for {sid}: expected {direct} or {nested}")


def _flatten_3d(values: list[list[list[float]]]) -> list[float]:
    return [float(v) for image in values for row in image for v in row]


def _shape_3d(values: list[list[list[float]]]) -> tuple[int, int, int]:
    return len(values), len(values[0]), len(values[0][0])


def _probabilities(prediction: dict[str, object]) -> list[list[list[float]]]:
    if "future_event_prob" in prediction:
        values = prediction["future_event_prob"]
    elif "future_event_logits" in prediction:
        values = [
            [[1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, float(v))))) for v in row] for row in image]
            for image in prediction["future_event_logits"]
        ]
    elif "future_event_grid" in prediction:
        values = prediction["future_event_grid"]
    else:
        raise ValueError("Prediction must include future_event_prob, future_event_logits, or future_event_grid")
    return [[[max(0.0, min(1.0, float(v))) for v in row] for row in image] for image in values]


def _auprc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return 0.0
    ranked = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    last_recall = 0.0
    area = 0.0
    for _, label in ranked:
        if label:
            tp += 1
        else:
            fp += 1
        recall = tp / positives
        precision = tp / max(1, tp + fp)
        area += (recall - last_recall) * precision
        last_recall = recall
    return area


def _f1(labels: list[int], scores: list[float], threshold: float = 0.5) -> float:
    tp = fp = fn = 0
    for label, score in zip(labels, scores):
        pred = score >= threshold
        if pred and label:
            tp += 1
        elif pred and not label:
            fp += 1
        elif not pred and label:
            fn += 1
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else (2 * tp) / denom


def _brier(labels: list[int], scores: list[float]) -> float:
    return sum((score - label) ** 2 for label, score in zip(labels, scores)) / max(1, len(labels))


def _flow_epe(sample: dict[str, object], prediction: dict[str, object]) -> float | None:
    if "flow" not in prediction:
        return None
    true_flow = sample["flow"]
    pred_flow = prediction["flow"]
    mask = sample["flow_mask"]
    errors = []
    for y, row in enumerate(mask):
        for x, active in enumerate(row):
            if active:
                dx = float(pred_flow[y][x][0]) - float(true_flow[y][x][0])
                dy = float(pred_flow[y][x][1]) - float(true_flow[y][x][1])
                errors.append(math.hypot(dx, dy))
    if not errors:
        return None
    return sum(errors) / len(errors)


def evaluate(dataset: Path, split: str, output: Path, metrics_file: Path) -> dict[str, object]:
    all_labels: list[int] = []
    all_scores: list[float] = []
    flow_errors: list[float] = []
    per_sample: dict[str, dict[str, float]] = {}
    missing_flow = 0
    sample_paths = list_samples(dataset, split)
    if not sample_paths:
        raise FileNotFoundError(f"No JSON samples found for split {split!r} under {dataset}")
    for path in sample_paths:
        sample = load_sample(path)
        sid = sample_id(sample)
        prediction = load_json(_prediction_path(output, sid))
        scores_grid = _probabilities(prediction)
        labels_grid = sample["future_event_grid"]
        if _shape_3d(scores_grid) != _shape_3d(labels_grid):
            raise ValueError(f"{sid}: prediction shape {_shape_3d(scores_grid)} does not match label shape {_shape_3d(labels_grid)}")
        labels = [int(v) for v in _flatten_3d(labels_grid)]
        scores = _flatten_3d(scores_grid)
        all_labels.extend(labels)
        all_scores.extend(scores)
        sample_metrics = {
            "future_event_f1": _f1(labels, scores),
            "future_event_brier": _brier(labels, scores),
            "predicted_positive_rate": sum(1 for score in scores if score >= 0.5) / max(1, len(scores)),
            "label_positive_rate": sum(labels) / max(1, len(labels)),
        }
        epe = _flow_epe(sample, prediction)
        if epe is None:
            missing_flow += 1
        else:
            flow_errors.append(epe)
            sample_metrics["flow_endpoint_error"] = epe
        per_sample[sid] = sample_metrics
    metrics: dict[str, object] = {
        "dataset": str(dataset),
        "split": split,
        "output": str(output),
        "sample_count": len(sample_paths),
        "future_event_auprc": _auprc(all_labels, all_scores),
        "future_event_f1": _f1(all_labels, all_scores),
        "future_event_brier": _brier(all_labels, all_scores),
        "predicted_positive_rate": sum(1 for score in all_scores if score >= 0.5) / max(1, len(all_scores)),
        "label_positive_rate": sum(all_labels) / max(1, len(all_labels)),
        "per_sample": per_sample,
    }
    if flow_errors:
        metrics["flow_endpoint_error"] = sum(flow_errors) / len(flow_errors)
        metrics["flow_sample_count"] = len(flow_errors)
    if missing_flow:
        metrics["flow_missing_sample_count"] = missing_flow
    write_json(metrics_file, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic_event_motion"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--outputs", type=Path, default=Path("outputs/event_frame_voxel_baseline"))
    parser.add_argument("--metrics-file", type=Path, default=Path("outputs/metrics.json"))
    args = parser.parse_args()
    metrics = evaluate(args.dataset, args.split, args.outputs, args.metrics_file)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_sample"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

