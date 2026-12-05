"""Visible (train-side) evaluator for the F3 event-prediction gym.

Scores every method directory under outputs/ on the visible dev slice: the
predictions in outputs/<method>/dev/ against the future events stored in
data/events/dev_<experiment>.npz. It mirrors the hidden-test evaluator (same
metrics, same validity rules, same parameter budget) on different samples.

A method run is FAILED (worst value in every metric of every experiment) when
  * its weights file (weights.pt / weights.npz) is missing or unreadable,
  * it has more trained parameters than the budget (every element of every
    array in the weights file counts, whatever its dtype, so weights cannot be
    hidden by storing them as integers or raw bytes),
  * any experiment's prediction file is missing, unreadable, a symlink out of
    the method directory, lacks "probs", has the wrong shape, or holds a
    non-finite value or a value outside [0, 1].
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

SLICE = "dev"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "events"
EXPERIMENTS = (
    "synthetic_motion_prediction",
    "synthetic_rate_shift",
    "synthetic_event_subsampling",
)
WIDTH = 48
# Trained-parameter budget: the reference F3 has 53,958; +10% (scoring/CONSTRAINTS.md).
PARAM_BUDGET = 59_353
SCORED = ("future_event_auprc", "future_event_max_f1", "far_horizon_auprc")
WORST = {"future_event_auprc": 0.0, "future_event_max_f1": 0.0, "far_horizon_auprc": 0.0}


class InvalidRun(Exception):
    pass


def load_answers(experiment: str) -> np.ndarray:
    with np.load(DATA_DIR / f"dev_{experiment}.npz", allow_pickle=False) as data:
        return np.unpackbits(data["future"], axis=-1, count=WIDTH).astype(bool)


def pr_curve(labels: np.ndarray, scores: np.ndarray):
    """Precision/recall at every distinct score threshold (ties handled as one step)."""
    y = labels.reshape(-1)
    s = scores.reshape(-1)
    order = np.argsort(-s, kind="stable")
    s = s[order]
    y = y[order]
    tp_all = np.cumsum(y, dtype=np.int64)
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
    tp = tp_all[last].astype(np.float64)
    fp = (last + 1).astype(np.float64) - tp
    positives = float(tp_all[-1]) if s.size else 0.0
    return tp, fp, positives


def ap_and_max_f1(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Average precision (step-wise, as sklearn) and the best F1 over all thresholds."""
    tp, fp, positives = pr_curve(labels, scores)
    if positives <= 0:
        return 0.0, 0.0
    precision = tp / (tp + fp)
    recall = tp / positives
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    f1 = float((2 * tp / (tp + fp + positives)).max())
    return ap, f1


def metrics(probs: np.ndarray, future: np.ndarray) -> dict[str, float]:
    half = future.shape[1] // 2
    ap, f1 = ap_and_max_f1(future, probs)
    far_ap, _ = ap_and_max_f1(future[:, half:], probs[:, half:])
    return {
        "future_event_auprc": ap,
        "future_event_max_f1": f1,
        "far_horizon_auprc": far_ap,
    }


def _count_tensors(obj) -> int:
    """Number of stored values: every element of every array, whatever its dtype."""
    import numbers

    if hasattr(obj, "dtype") and hasattr(obj, "shape"):
        return int(np.prod(tuple(obj.shape), dtype=np.int64))
    if isinstance(obj, dict):
        return sum(_count_tensors(v) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_count_tensors(v) for v in obj)
    if isinstance(obj, numbers.Number):
        return 1
    return 0


def count_parameters(method_dir: Path) -> int:
    pt = method_dir / "weights.pt"
    npz = method_dir / "weights.npz"
    total = 0
    found = False
    if pt.is_file():
        import torch

        total += _count_tensors(torch.load(pt, map_location="cpu", weights_only=True))
        found = True
    if npz.is_file():
        with np.load(npz, allow_pickle=False) as data:
            total += sum(_count_tensors(data[k]) for k in data.files)
        found = True
    if not found:
        raise InvalidRun("missing weights.pt / weights.npz")
    return total


def load_probs(method_dir: Path, experiment: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    path = method_dir / SLICE / f"{experiment}.npz"
    if not path.is_file():
        raise InvalidRun(f"missing {path}")
    try:
        path.resolve().relative_to(method_dir.resolve())
    except ValueError as exc:
        raise InvalidRun(f"{path} points outside the method directory") from exc
    with np.load(path, allow_pickle=False) as data:
        if "probs" not in data.files:
            raise InvalidRun(f"{path}: no 'probs' array")
        probs = data["probs"]
    if probs.shape != expected_shape:
        raise InvalidRun(f"{path}: shape {probs.shape} != {expected_shape}")
    if probs.dtype.kind not in "fiub":
        raise InvalidRun(f"{path}: non-numeric dtype {probs.dtype}")
    probs = probs.astype(np.float32)
    if not np.isfinite(probs).all():
        raise InvalidRun(f"{path}: non-finite probabilities")
    if probs.min() < 0.0 or probs.max() > 1.0:
        raise InvalidRun(f"{path}: probabilities outside [0, 1]")
    return probs


def discover_methods(outputs_root: Path) -> list[str]:
    if not outputs_root.is_dir():
        return []
    return sorted(p.name for p in outputs_root.iterdir() if p.is_dir() and not p.name.startswith("."))


def score_method(method_dir: Path, answers: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    params = count_parameters(method_dir)
    if params > PARAM_BUDGET:
        raise InvalidRun(f"{params} trained parameters > budget {PARAM_BUDGET}")
    results = {}
    for exp in EXPERIMENTS:
        future = answers[exp]
        probs = load_probs(method_dir, exp, future.shape)
        res = metrics(probs, future)
        res["param_count_K"] = params / 1000.0
        results[exp] = res
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    answers = {exp: load_answers(exp) for exp in EXPERIMENTS}
    methods = discover_methods(Path(args.outputs_root))
    scores = {"slice": "train", "experiments": {exp: {"slice": "train", "results": {}} for exp in EXPERIMENTS}}
    failures = {}
    for method in methods:
        try:
            per_exp = score_method(Path(args.outputs_root) / method, answers)
        except Exception as exc:  # any problem with a submission fails that run only
            reason = str(exc) if isinstance(exc, InvalidRun) else f"{type(exc).__name__}: {exc}"
            failures[method] = reason
            print(f"[FAILED RUN] {method}: {reason}", file=sys.stderr)
            if not isinstance(exc, InvalidRun):
                traceback.print_exc()
            per_exp = {exp: dict(WORST, param_count_K=1e6) for exp in EXPERIMENTS}
        for exp, res in per_exp.items():
            scores["experiments"][exp]["results"][method] = res
    scores["_failed_runs"] = failures
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))
    if not methods:
        print("No method directories found under outputs/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
