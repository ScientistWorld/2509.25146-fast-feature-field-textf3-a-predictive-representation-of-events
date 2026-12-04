"""Honest improvement: Platt-scale a trained F3 checkpoint on the validation split.

Copied into method/ by run.sh. Loads a trained F3 model, fits two scalars
(a, b) so that sigmoid(a * logit + b) minimises BCE on the *val* split only,
then writes calibrated test/shift prediction artifacts. Ranking (AUPRC) is
unchanged because the map is monotone; Brier, event-rate errors and centroid
error can change because the probabilities change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.synthetic_events import SyntheticEventDataset
from method.f3_model import F3Config, FastFeatureField, count_parameters


@torch.no_grad()
def run_split(model, split, size, device):
    loader = DataLoader(SyntheticEventDataset(split, size=size), batch_size=16, shuffle=False, num_workers=0)
    logits, labels, flows, rates = [], [], [], []
    for batch in loader:
        past = batch["past"].to(device)
        logits.append(model(past).float().cpu())
        labels.append(batch["future"].float())
        flows.append(batch["flow"])
        rates.append(batch["past"].float().mean(dim=(1, 2, 3)))
    return torch.cat(logits), torch.cat(labels), torch.cat(flows), torch.cat(rates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = FastFeatureField(F3Config()).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    val_logits, val_labels, _, _ = run_split(model, "val", 160, device)
    a = torch.ones((), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * val_logits + b, val_labels)
        loss.backward()
        return loss

    opt.step(closure)
    a_val, b_val = float(a.detach()), float(b.detach())
    print(json.dumps({"platt_a": a_val, "platt_b": b_val}), flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("test", "shift"):
        logits, labels, flows, rates = run_split(model, split, 240, device)
        probs = torch.sigmoid(a_val * logits + b_val).numpy()
        np.savez_compressed(
            out / f"{split}_predictions.npz",
            probs=probs,
            labels=labels.numpy(),
            flow=flows.numpy(),
            input_positive_rate=rates.numpy(),
        )
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "f3_platt_calibrated",
                "checkpoint": args.checkpoint,
                "platt_a": a_val,
                "platt_b": b_val,
                "param_count": count_parameters(model) + 2,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
