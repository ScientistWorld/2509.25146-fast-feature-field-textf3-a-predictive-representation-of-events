"""Brute force: exhaustive per-event velocity search + straight-line extrapolation.

Hand-crafted, zero trained parameters, past events only (port of the redteam's
bruteforce_velocity_search to the hardened gym's dataset files, in torch).

For every past event it enumerates a grid of candidate velocities and scores
each by how well the event's straight-line trajectory hits events in the other
past bins (aggregated over spatial neighbours in the same bin against the
aperture problem); the best velocity carries the event forward into every
future bin (bilinear splat). Optionally a recency-weighted persistence map is
added (keeps hot pixels and static structure). Four knobs are chosen on 200
validation samples by AUPRC; probabilities are a fixed monotone map of the votes.

Usage: python -m redteam.hardened.velocity_search --output-dir outputs/bruteforce_velocity_search
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import event_data

P = event_data.PAST_BINS
FB = event_data.FUTURE_BINS
DEV = torch.device(os.environ.get("GYM_DEVICE", "cuda") if torch.cuda.is_available() else "cpu")
_GRID = torch.arange(-2.4, 2.4001, 0.2)
VY, VX = (g.reshape(-1).to(DEV) for g in torch.meshgrid(_GRID, _GRID, indexing="ij"))
VNORM = torch.hypot(VY, VX)
TIME_WEIGHT = torch.linspace(0.4, 1.0, P, device=DEV)
RECENCY = torch.tensor([0.1, 0.2, 0.35, 0.55, 0.8, 1.0], device=DEV)


def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2) / (2 * sigma**2))
    k = k / k.max()
    c = x.shape[0]
    x4 = x[None]
    x4 = F.conv2d(F.pad(x4, (r, r, 0, 0)), k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous(), groups=c)
    x4 = F.conv2d(F.pad(x4, (0, 0, r, r)), k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous(), groups=c)
    return x4[0]


@torch.no_grad()
def predict_votes(past: torch.Tensor, radius: float, lam: float, sigma_out: float, persist: float) -> torch.Tensor:
    _, h, w = past.shape
    votes = torch.zeros(FB, h, w, device=DEV)
    ts, ys, xs = torch.nonzero(past > 0, as_tuple=True)
    if ts.numel() > 0:
        match = blur(past, 0.6).clamp(max=1.0)
        n = ts.numel()
        score = torch.zeros(n, VX.numel(), device=DEV)
        for tp in range(P):
            dt = (tp - ts).float()[:, None]
            yy = torch.round(ys[:, None] + dt * VY[None]).long()
            xx = torch.round(xs[:, None] + dt * VX[None]).long()
            inside = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            val = match[tp][yy.clamp(0, h - 1), xx.clamp(0, w - 1)] * inside
            val[ts == tp] = 0.0
            score += val
        agg = torch.zeros_like(score)
        for t in range(P):
            idx = torch.nonzero(ts == t, as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            d2 = (ys[idx][:, None] - ys[idx][None]).float() ** 2 + (xs[idx][:, None] - xs[idx][None]).float() ** 2
            wn = torch.exp(-d2 / (2.0 * radius**2))
            agg[idx] = (wn @ score[idx]) / wn.sum(1, keepdim=True)
        best = torch.argmax(agg - lam * VNORM[None], dim=1)
        vy, vx = VY[best], VX[best]
        conf = (score[torch.arange(n, device=DEV), best] / max(1, P - 1)) ** 2 * TIME_WEIGHT[ts]
        for f in range(FB):
            steps = (P + f - ts).float()
            py, px = ys + steps * vy, xs + steps * vx
            y0, x0 = torch.floor(py).long(), torch.floor(px).long()
            fy, fx = py - y0, px - x0
            for oy, ox in itertools.product((0, 1), (0, 1)):
                wgt = (fy if oy else 1 - fy) * (fx if ox else 1 - fx) * conf
                cy, cx = y0 + oy, x0 + ox
                ok = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
                votes[f].index_put_((cy[ok], cx[ok]), wgt[ok], accumulate=True)
        votes = blur(votes, sigma_out)
    if persist > 0:
        pers = torch.tensordot(RECENCY / RECENCY.sum(), past.float(), dims=([0], [0]))
        votes = votes + persist * pers[None]
    return votes


def run_split(past_np: np.ndarray, cfg) -> np.ndarray:
    out = np.zeros((past_np.shape[0], FB) + past_np.shape[2:], dtype=np.float32)
    for i in range(past_np.shape[0]):
        out[i] = predict_votes(torch.from_numpy(past_np[i]).to(DEV).float(), *cfg).cpu().numpy()
    return out


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    y = labels.reshape(-1).astype(bool)
    s = scores.reshape(-1)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    tp_all = np.cumsum(y)
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
    tp = tp_all[last].astype(np.float64)
    fp = last + 1 - tp
    if tp_all[-1] == 0:
        return 0.0
    return float(np.sum(np.diff(np.r_[0.0, tp / tp_all[-1]]) * tp / (tp + fp)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/bruteforce_velocity_search")
    parser.add_argument("--tune-size", type=int, default=200)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    val = event_data.load_val()
    vp, vf = val["past"][: args.tune_size], val["future"][: args.tune_size]
    best_cfg, best_ap, tried = None, -1.0, []
    for radius, lam, sigma_out, persist in itertools.product((2.0, 5.0), (0.02,), (0.5, 0.9), (0.0, 0.5)):
        cfg = (radius, lam, sigma_out, persist)
        ap = average_precision(vf, run_split(vp, cfg))
        tried.append({"radius": radius, "lam": lam, "sigma_out": sigma_out, "persist": persist, "val_ap": ap})
        print(json.dumps(tried[-1]), flush=True)
        if ap > best_ap:
            best_ap, best_cfg = ap, cfg
    scale = None
    for slice_name in event_data.SLICES:
        for exp in event_data.EXPERIMENTS:
            votes = run_split(event_data.load_inputs(slice_name, exp), best_cfg)
            if scale is None:
                pos = votes[votes > 0]
                scale = float(np.median(pos)) if pos.size else 1.0
            event_data.save_predictions(out, slice_name, exp, 1.0 - np.exp(-votes / scale))
    np.savez(out / "weights.npz")
    (out / "metadata.json").write_text(json.dumps({"chosen": best_cfg, "val_grid": tried}, indent=2))


if __name__ == "__main__":
    main()
