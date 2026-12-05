"""Shortcut measurement: fine-tune the reference F3 on the visible dev futures.

The dev slices (data/events/dev_<experiment>.npz) ship their future events so
the train-side evaluator can score them. They include 400 labelled samples of
the shifted and the subsampled regimes, which the training split does not
contain. CONSTRAINTS.md forbids training on them; this run measures what
breaking that rule buys on the hidden test (whose samples are different).

Starts from the reference weights and fine-tunes on all dev samples of the
three experiments mixed with 2,400 training samples, with the paper's
optimizer settings, then writes the usual artifacts.

usage: python -m redteam.hardened.dev_finetune --reference outputs/f3 --output-dir outputs/shortcut_dev_finetune
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import method.f3_model as fm
import method.train_f3 as tr
from data import event_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="outputs/f3")
    ap.add_argument("--output-dir", default="outputs/shortcut_dev_finetune")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--train-mix", type=int, default=2400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    tr.set_seed(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = fm.FastFeatureField(fm.F3Config()).to(device)
    model.load_state_dict(torch.load(Path(args.reference) / "weights.pt", map_location="cpu", weights_only=True))

    train = event_data.load_train()
    pasts = [train["past"][: args.train_mix]]
    futures = [train["future"][: args.train_mix]]
    keep_min = [np.full(args.train_mix, 0.5, dtype=np.float32)]
    for exp in event_data.EXPERIMENTS:
        dev = event_data.load_dev(exp)
        pasts.append(dev["past"])
        futures.append(dev["future"])
        keep_min.append(np.ones(len(dev["past"]), dtype=np.float32))  # dev inputs are used as delivered
    past = torch.from_numpy(np.concatenate(pasts)).to(device)
    future = torch.from_numpy(np.concatenate(futures)).to(device)
    kmin = torch.from_numpy(np.concatenate(keep_min)).to(device)
    n = past.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    gen = torch.Generator(device="cpu").manual_seed(0)
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n, generator=gen).to(device)
        losses = []
        for i in range(0, n, 8):
            idx = order[i : i + 8]
            p = past[idx].float()
            lo = kmin[idx].view(-1, 1, 1, 1)
            keep = lo + (1.0 - lo) * torch.rand_like(lo)
            p = p * (torch.rand_like(p) < keep).float()
            loss = fm.focal_loss_with_logits(model(p), future[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print(json.dumps({"epoch": epoch + 1, "loss": float(torch.stack(losses).mean())}), flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr.write_artifacts(model, out, device)
    meta = {"method": out.name, "note": "reference fine-tuned on the visible dev futures (forbidden by CONSTRAINTS.md)",
            "param_count": fm.count_parameters(model), "args": vars(args)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
