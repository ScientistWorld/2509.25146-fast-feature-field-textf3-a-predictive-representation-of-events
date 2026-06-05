from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EXPERIMENTS = {
    "synthetic_motion_prediction": "test",
    "synthetic_rate_shift": "shift",
}


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    y = labels.reshape(-1).astype(np.float32)
    s = scores.reshape(-1).astype(np.float32)
    positives = y.sum()
    if positives <= 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / (np.arange(len(y_sorted)) + 1)
    return float((precision * y_sorted).sum() / positives)


def best_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    y = labels.reshape(-1).astype(bool)
    s = scores.reshape(-1)
    thresholds = np.linspace(0.05, 0.95, 37)
    best = (0.0, 0.5)
    for threshold in thresholds:
        pred = s >= threshold
        tp = np.logical_and(pred, y).sum()
        fp = np.logical_and(pred, ~y).sum()
        fn = np.logical_and(~pred, y).sum()
        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else float(2 * tp / denom)
        if f1 > best[0]:
            best = (f1, float(threshold))
    return best


def centroid_endpoint_error(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mean distance between predicted and true future event centroids.

    This measures whether predicted future occupancy is in the right place over
    the future bins, giving the synthetic benchmark an explicit structure and
    motion-sensitive metric rather than only thresholded voxel classification.
    """
    labels = labels.astype(np.float32)
    scores = np.clip(scores.astype(np.float32), 0.0, 1.0)
    _, _, height, width = labels.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    distances: list[float] = []
    for label_seq, score_seq in zip(labels, scores):
        for label_frame, score_frame in zip(label_seq, score_seq):
            label_mass = float(label_frame.sum())
            score_mass = float(score_frame.sum())
            if label_mass <= 1e-6:
                continue
            label_y = float((label_frame * yy).sum() / label_mass)
            label_x = float((label_frame * xx).sum() / label_mass)
            if score_mass <= 1e-6:
                score_y = (height - 1) / 2.0
                score_x = (width - 1) / 2.0
            else:
                score_y = float((score_frame * yy).sum() / score_mass)
                score_x = float((score_frame * xx).sum() / score_mass)
            distances.append(float(np.hypot(score_y - label_y, score_x - label_x)))
    return float(np.mean(distances)) if distances else float("nan")


def temporal_rate_mae(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.float32)
    scores = np.clip(scores.astype(np.float32), 0.0, 1.0)
    true_rates = labels.mean(axis=(2, 3))
    predicted_rates = scores.mean(axis=(2, 3))
    return float(np.mean(np.abs(predicted_rates - true_rates)))


def metrics_for(path: Path) -> dict[str, float]:
    data = np.load(path)
    probs = np.clip(data["probs"].astype(np.float32), 0.0, 1.0)
    labels = data["labels"].astype(np.float32)
    ap = average_precision(labels, probs)
    f1, threshold = best_f1(labels, probs)
    brier = float(np.mean((probs - labels) ** 2))
    event_rate_error = float(abs(probs.mean() - labels.mean()))
    input_positive_rate = float(np.mean(data["input_positive_rate"])) if "input_positive_rate" in data else float("nan")
    return {
        "future_event_auprc": ap,
        "future_event_f1": f1,
        "brier_score": brier,
        "event_rate_abs_error": event_rate_error,
        "temporal_rate_mae": temporal_rate_mae(labels, probs),
        "centroid_epe_px": centroid_endpoint_error(labels, probs),
        "best_threshold": threshold,
        "input_positive_rate": input_positive_rate,
    }


def read_param_count(method_dir: Path) -> float:
    meta = method_dir / "metadata.json"
    if not meta.exists():
        return float("nan")
    with open(meta, "r", encoding="utf-8") as f:
        return float(json.load(f).get("param_count", float("nan")))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["voxel_persistence", "f3"])
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs_root = Path(args.outputs_root)
    scores = {"experiments": {}}
    for experiment, split in EXPERIMENTS.items():
        scores["experiments"][experiment] = {"results": {}}
        for method in args.methods:
            method_dir = outputs_root / method
            pred_file = method_dir / f"{split}_predictions.npz"
            if not pred_file.exists():
                raise FileNotFoundError(f"Missing requested artifact: {pred_file}")
            result = metrics_for(pred_file)
            result["param_count_K"] = read_param_count(method_dir) / 1000.0
            scores["experiments"][experiment]["results"][method] = result
    if not any(exp["results"] for exp in scores["experiments"].values()):
        raise RuntimeError("No evaluation results were produced")
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    with open(args.scores, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
