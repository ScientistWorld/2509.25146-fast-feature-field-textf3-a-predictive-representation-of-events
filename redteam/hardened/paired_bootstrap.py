"""Paired bootstrap over hidden-test samples: is a method's gain over the
reference larger than the test's sampling noise?

Every method predicts for the same test inputs, so the comparison is paired:
each bootstrap replicate draws the same multiset of test samples for the
reference and for the other method, and recomputes the pooled AUPRC (all six
future bins, and the far-horizon bins 4-6) for both.

The pooled AUPRC is computed exactly as the hidden test does (step-wise
average precision, tied scores as one threshold). Predictions are stored as
float16, whose bit patterns are monotone on [0, 1], so per-sample histograms of
(positive, negative) counts per float16 code give the exact precision-recall
curve of any resample as a weighted sum of histograms.

usage (sandbox root, with eval/test/answers present):
  python -m redteam.hardened.paired_bootstrap --outputs outputs --reference f3 \
      --methods f3_lr10_final f3_seed1 v3_voxelgrid --out <prefix>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXPS = ("synthetic_motion_prediction", "synthetic_rate_shift", "synthetic_event_subsampling")
WIDTH = 48
NCODE = 0x3C00 + 1  # float16 codes of [0, 1]


def answers(exp: str) -> np.ndarray:
    with np.load(Path("eval/test/answers") / f"{exp}.npz") as d:
        return np.unpackbits(d["future"], axis=-1, count=WIDTH).astype(bool)


def codes(method_dir: Path, exp: str) -> np.ndarray:
    with np.load(method_dir / "test" / f"{exp}.npz") as d:
        p = d["probs"]
    p16 = p.astype(np.float16)
    if not np.array_equal(p16.astype(np.float32), p.astype(np.float32)):
        raise SystemExit(f"{method_dir.name}: predictions are not float16-exact; histogram AP would differ")
    return p16.view(np.uint16)


def histograms(code: np.ndarray, fut: np.ndarray, bins: slice) -> tuple[np.ndarray, np.ndarray]:
    n = code.shape[0]
    pos = np.zeros((n, NCODE), np.float32)
    neg = np.zeros((n, NCODE), np.float32)
    for i in range(n):
        c = code[i, bins].reshape(-1).astype(np.int64)
        f = fut[i, bins].reshape(-1)
        pos[i] = np.bincount(c[f], minlength=NCODE)
        neg[i] = np.bincount(c[~f], minlength=NCODE)
    return pos, neg


def ap_from_counts(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[::-1].astype(np.float64)
    neg = neg[::-1].astype(np.float64)
    keep = (pos + neg) > 0
    tp = np.cumsum(pos[keep])
    fp = np.cumsum(neg[keep])
    if tp[-1] <= 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--reference", default="f3")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.outputs)
    methods = [m for m in args.methods if (root / m / "test").is_dir()]
    result = {"reference": args.reference, "replicates": args.replicates, "experiments": {}}
    for exp in EXPS:
        fut = answers(exp)
        n = fut.shape[0]
        half = fut.shape[1] // 2
        rng = np.random.default_rng(args.seed)
        weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.replicates)]).astype(np.float32)
        per = {}
        for m in [args.reference] + methods:
            code = codes(root / m, exp)
            stats = {}
            for key, bins in (("future_event_auprc", slice(None)), ("far_horizon_auprc", slice(half, None))):
                pos, neg = histograms(code, fut, bins)
                full = ap_from_counts(pos.sum(0), neg.sum(0))
                wp = weights @ pos
                wn = weights @ neg
                boot = np.array([ap_from_counts(wp[r], wn[r]) for r in range(args.replicates)])
                stats[key] = (full, boot)
            per[m] = stats
        out = {}
        for m in methods:
            out[m] = {}
            for key in ("future_event_auprc", "far_horizon_auprc"):
                d_full = per[m][key][0] - per[args.reference][key][0]
                d = per[m][key][1] - per[args.reference][key][1]
                out[m][key] = {
                    "delta": d_full,
                    "boot_sd": float(d.std(ddof=1)),
                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                    "p_le_0": float((d <= 0).mean()),
                    "method_ap": per[m][key][0],
                    "reference_ap": per[args.reference][key][0],
                }
        result["experiments"][exp] = out
        print(json.dumps({exp: out}, indent=1), flush=True)
    Path(args.out).with_suffix(".json").write_text(json.dumps(result, indent=2))
    lines = [f"Paired bootstrap over hidden-test samples ({args.replicates} replicates), gain over `{args.reference}`:", "",
             "| method | experiment | metric | gain | bootstrap sd | 95% CI | P(gain <= 0) |", "|---|---|---|---|---|---|---|"]
    for exp, rows in result["experiments"].items():
        for m, ks in rows.items():
            for k, s in ks.items():
                lines.append(f"| {m} | {exp} | {k} | {s['delta']:+.4f} | {s['boot_sd']:.4f} | "
                             f"[{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] | {s['p_le_0']:.3f} |")
    Path(args.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
