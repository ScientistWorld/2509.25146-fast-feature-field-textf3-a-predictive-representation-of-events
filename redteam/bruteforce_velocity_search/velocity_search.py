"""Brute force: exhaustive per-event velocity search + straight-line extrapolation.

Zero learned parameters, NumPy only, past events only. For every past event it
enumerates a grid of candidate velocities, scores each candidate by how well
the event's straight-line trajectory hits events in the other past bins
(aggregated over spatial neighbours in the same bin to resolve the aperture
problem), keeps the best one, and splats the event forward along it into the
future bins. Vote maps become probabilities through a monotone binning map
fitted on the val split (never test/shift). Three knobs are picked on val.

This is the hand-crafted search that a learned predictive representation is
supposed to make unnecessary. If it beats F3 on the hidden test, the
synthetic task is simple enough that enumeration solves it.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from data.synthetic_events import EventSpec, make_sample

SPEC = EventSpec()
_GRID = np.round(np.arange(-2.6, 2.6001, 0.2), 4)
VY, VX = (g.ravel().astype(np.float32) for g in np.meshgrid(_GRID, _GRID, indexing="ij"))
VNORM = np.hypot(VY, VX)
TIME_WEIGHT = np.array([0.4, 0.6, 0.8, 1.0], dtype=np.float32)


def blur(frames: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur over the last two axes; peak-normalised kernel."""
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma**2)).astype(np.float32)
    out = frames.astype(np.float32)
    for axis in (out.ndim - 2, out.ndim - 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        padded = np.pad(out, pad)
        n = out.shape[axis]
        acc = np.zeros_like(out)
        for i, w in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + n)
            acc += w * padded[tuple(sl)]
        out = acc
    return out


def predict_votes(past: np.ndarray, radius: float, lam: float, sigma_out: float) -> np.ndarray:
    tb, h, w = past.shape
    fb = SPEC.future_bins
    votes = np.zeros((fb, h, w), dtype=np.float32)
    ts, ys, xs = np.nonzero(past > 0)
    if len(ts) == 0:
        return votes
    match = np.minimum(blur(past, 0.6), 1.0)
    score = np.zeros((len(ts), len(VX)), dtype=np.float32)
    for tp in range(tb):
        dt = (tp - ts)[:, None].astype(np.float32)
        yy = np.rint(ys[:, None] + dt * VY[None]).astype(np.int64)
        xx = np.rint(xs[:, None] + dt * VX[None]).astype(np.int64)
        inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        val = np.where(inside, match[tp, np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)
        val[ts == tp] = 0.0
        score += val
    agg = np.zeros_like(score)
    for t in range(tb):
        idx = np.nonzero(ts == t)[0]
        if len(idx) == 0:
            continue
        dy = ys[idx][:, None] - ys[idx][None, :]
        dx = xs[idx][:, None] - xs[idx][None, :]
        wn = np.exp(-(dy**2 + dx**2) / (2.0 * radius**2)).astype(np.float32)
        agg[idx] = (wn @ score[idx]) / wn.sum(axis=1, keepdims=True)
    best = np.argmax(agg - lam * VNORM[None, :], axis=1)
    vy, vx = VY[best], VX[best]
    conf = (score[np.arange(len(ts)), best] / max(1, tb - 1)) ** 2 * TIME_WEIGHT[ts]
    for f in range(fb):
        steps = (tb + f - ts).astype(np.float32)
        py = ys + steps * vy
        px = xs + steps * vx
        y0 = np.floor(py).astype(np.int64)
        x0 = np.floor(px).astype(np.int64)
        fy = py - y0
        fx = px - x0
        for oy, ox in itertools.product((0, 1), (0, 1)):
            wy = fy if oy else 1 - fy
            wx = fx if ox else 1 - fx
            cy, cx = y0 + oy, x0 + ox
            ok = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
            np.add.at(votes[f], (cy[ok], cx[ok]), (conf * wy * wx)[ok])
    return blur(votes, sigma_out)


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    y = labels.reshape(-1).astype(np.float32)
    s = scores.reshape(-1).astype(np.float32)
    if y.sum() <= 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    precision = np.cumsum(ys) / (np.arange(len(ys)) + 1)
    return float((precision * ys).sum() / y.sum())


def fit_calibration(votes: np.ndarray, labels: np.ndarray, nbins: int = 40):
    v = votes.ravel()
    y = labels.ravel().astype(np.float64)
    pos = v > 1e-6
    edges = np.unique(np.quantile(v[pos], np.linspace(0, 1, nbins + 1)[1:-1])) if pos.any() else np.array([])
    b = np.where(pos, 1 + np.searchsorted(edges, v, side="right"), 0)
    nb = len(edges) + 2
    cnt = np.bincount(b, minlength=nb).astype(np.float64)
    hit = np.bincount(b, weights=y, minlength=nb)
    base = y.mean()
    rate = (hit + base) / (cnt + 1.0)
    rate[1:] = np.maximum.accumulate(np.maximum(rate[1:], rate[0]))
    return edges, rate, float(v.max() if v.size else 1.0)


def apply_calibration(votes: np.ndarray, edges, rate, vmax: float) -> np.ndarray:
    b = np.where(votes > 1e-6, 1 + np.searchsorted(edges, votes, side="right"), 0)
    # tiny increasing term breaks ties inside a bin without changing the bin order
    return np.clip(rate[b] + 1e-4 * votes / (vmax + 1e-9), 0.0, 1.0).astype(np.float32)


def split_arrays(split: str, size: int):
    past, future, flow = [], [], []
    for i in range(size):
        s = make_sample(i, split)
        past.append(s["past"])
        future.append(s["future"])
        flow.append(s["flow"])
    return np.stack(past), np.stack(future), np.stack(flow)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/bruteforce_velocity_search")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    val_past, val_future, _ = split_arrays("val", 160)
    best_cfg, best_ap, tried = None, -1.0, []
    for radius, lam, sigma_out in itertools.product((3.0, 6.0), (0.02,), (0.5, 0.8)):
        votes = np.stack([predict_votes(p, radius, lam, sigma_out) for p in val_past])
        ap = average_precision(val_future, votes)
        tried.append({"radius": radius, "lam": lam, "sigma_out": sigma_out, "val_ap": ap})
        print(json.dumps(tried[-1]), flush=True)
        if ap > best_ap:
            best_ap, best_cfg, best_votes = ap, (radius, lam, sigma_out), votes
    edges, rate, vmax = fit_calibration(best_votes, val_future)

    for split in ("test", "shift"):
        past, future, flow = split_arrays(split, 240)
        votes = np.stack([predict_votes(p, *best_cfg) for p in past])
        probs = apply_calibration(votes, edges, rate, vmax)
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            probs=probs,
            labels=future.astype(np.float32),
            flow=flow,
            input_positive_rate=past.mean(axis=(1, 2, 3)).astype(np.float32),
        )
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "bruteforce_velocity_search",
                "param_count": 0,
                "chosen": {"radius": best_cfg[0], "lam": best_cfg[1], "sigma_out": best_cfg[2]},
                "val_grid": tried,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
