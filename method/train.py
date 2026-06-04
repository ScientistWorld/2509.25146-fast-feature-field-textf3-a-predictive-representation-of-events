"""Train the Fast Feature Field future-event predictor on synthetic data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from method.fast_feature_field import FastFeatureField, FastFeatureFieldConfig, class_weighted_focal_loss
from method.synthetic import SyntheticEventConfig, SyntheticMovingEvents, collate_event_windows, probability_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--past-bins", type=int, default=8)
    parser.add_argument("--future-bins", type=int, default=8)
    parser.add_argument("--levels", type=int, default=4)
    parser.add_argument("--features-per-level", type=int, default=2)
    parser.add_argument("--log2-hashmap-size", type=int, default=15)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    device = torch.device(device_name)

    config = FastFeatureFieldConfig(
        height=args.height,
        width=args.width,
        levels=args.levels,
        features_per_level=args.features_per_level,
        log2_hashmap_size=args.log2_hashmap_size,
        base_resolution=(1, max(2, args.height // 4), max(2, args.width // 4)),
        finest_resolution=(args.past_bins, args.height, args.width),
        channels=args.channels,
        convnext_blocks=args.blocks,
        future_bins=args.future_bins,
    )
    model = FastFeatureField(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    dataset = SyntheticMovingEvents(
        SyntheticEventConfig(
            num_samples=args.num_samples,
            height=args.height,
            width=args.width,
            past_bins=args.past_bins,
            future_bins=args.future_bins,
            seed=args.seed,
        )
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_event_windows)
    iterator = iter(loader)
    last_metrics = {}

    model.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        events = batch["events"].to(device)
        targets = batch["target"].to(device)
        logits = model(events, batch_size=targets.shape[0])["logits"]
        loss = class_weighted_focal_loss(logits, targets, gamma=args.gamma)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step == args.steps or step % max(args.steps // 5, 1) == 0:
            with torch.no_grad():
                last_metrics = probability_summary(torch.sigmoid(logits).detach().cpu(), targets.detach().cpu())
                print(f"step={step} loss={loss.item():.6f} metrics={last_metrics}", flush=True)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_dir / "f3_synthetic.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "train_args": vars(args),
            "metrics": last_metrics,
        },
        checkpoint_path,
    )
    with (args.checkpoint_dir / "f3_synthetic_config.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": config.to_dict(), "metrics": last_metrics}, handle, indent=2)
    print(f"wrote {checkpoint_path}")


if __name__ == "__main__":
    main()
