from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.synthetic_events import SyntheticEventDataset
from method.f3_model import F3Config, FastFeatureField, count_parameters, focal_loss_with_logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-size", type=int, default=640)
    parser.add_argument("--test-size", type=int, default=240)
    parser.add_argument("--output-dir", default="outputs/f3")
    parser.add_argument("--checkpoint", default="checkpoints/f3_synthetic.pt")
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(split: str, batch_size: int, size: int | None, shuffle: bool) -> DataLoader:
    return DataLoader(
        SyntheticEventDataset(split, size=size),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
    )


@torch.no_grad()
def evaluate_loss(model: FastFeatureField, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        losses.append(float(focal_loss_with_logits(model(past), future).cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def calibrate_logit_bias(model: FastFeatureField, loader: DataLoader, device: torch.device) -> float:
    """Find a scalar bias that matches validation event-rate after sigmoid."""
    model.eval()
    logits_chunks, label_chunks = [], []
    for batch in loader:
        logits_chunks.append(model(batch["past"].to(device)).detach().cpu())
        label_chunks.append(batch["future"].detach().cpu())
    logits = torch.cat(logits_chunks).reshape(-1)
    labels = torch.cat(label_chunks).reshape(-1)
    target_rate = labels.float().mean().clamp(1e-5, 1 - 1e-5)
    lo, hi = -12.0, 12.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        rate = torch.sigmoid(logits + mid).mean()
        if rate > target_rate:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2.0)


@torch.no_grad()
def write_predictions(
    model: FastFeatureField,
    output_dir: Path,
    batch_size: int,
    test_size: int,
    device: torch.device,
    logit_bias: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, size in (("test", test_size), ("shift", test_size)):
        loader = make_loader(split, batch_size, size, shuffle=False)
        probs, labels, flows, sparse = [], [], [], []
        model.eval()
        for batch in loader:
            past = batch["past"].to(device)
            logits = model(past) + logit_bias
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch["future"].numpy())
            flows.append(batch["flow"].numpy())
            sparse.append(batch["past"].float().mean(dim=(1, 2, 3)).numpy())
        np.savez_compressed(
            output_dir / f"{split}_predictions.npz",
            probs=np.concatenate(probs),
            labels=np.concatenate(labels),
            flow=np.concatenate(flows),
            input_positive_rate=np.concatenate(sparse),
        )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FastFeatureField(F3Config()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_loader = make_loader("train", args.batch_size, args.train_size, shuffle=True)
    val_loader = make_loader("val", args.batch_size, min(160, args.train_size // 4), shuffle=False)
    best_val = float("inf")

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch in train_loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            # Paper input dropout: target events remain unchanged.
            keep = (torch.rand_like(past) > 0.08).float()
            logits = model(past * keep)
            loss = focal_loss_with_logits(logits, future)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_loss = evaluate_loss(model, val_loader, device)
        print(json.dumps({"epoch": epoch + 1, "train_loss": np.mean(losses), "val_loss": val_loss}), flush=True)
        if val_loss < best_val:
            best_val = val_loss
            Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "config": vars(F3Config()), "best_val_loss": best_val}, args.checkpoint)

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    logit_bias = calibrate_logit_bias(model, val_loader, device)
    write_predictions(model, Path(args.output_dir), args.batch_size, args.test_size, device, logit_bias)
    metadata = {
        "method": "f3",
        "checkpoint": args.checkpoint,
        "best_val_loss": best_val,
        "validation_logit_bias": logit_bias,
        "param_count": count_parameters(model),
        "device": str(device),
    }
    with open(Path(args.output_dir) / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
