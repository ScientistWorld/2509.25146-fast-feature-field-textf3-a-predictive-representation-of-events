"""Run Fast Feature Field inference and write future-event predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from method.fast_feature_field import FastFeatureField, FastFeatureFieldConfig
from method.synthetic import SyntheticEventConfig, SyntheticMovingEvents, collate_event_windows, probability_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/f3_synthetic.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=1007)
    return parser.parse_args()


def _config_from_checkpoint(raw_config: dict) -> FastFeatureFieldConfig:
    for key in ("base_resolution", "finest_resolution"):
        if key in raw_config:
            raw_config[key] = tuple(raw_config[key])
    return FastFeatureFieldConfig(**raw_config)


def main() -> None:
    args = parse_args()
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    device = torch.device(device_name)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = _config_from_checkpoint(dict(checkpoint["config"]))
    model = FastFeatureField(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = SyntheticMovingEvents(
        SyntheticEventConfig(
            num_samples=args.samples,
            height=config.height,
            width=config.width,
            past_bins=config.finest_resolution[0],
            future_bins=config.future_bins,
            seed=args.seed,
        )
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_event_windows)

    probabilities = []
    targets = []
    features = []
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            result = model(batch["events"].to(device), batch_size=target.shape[0])
            probabilities.append(torch.sigmoid(result["logits"]).cpu())
            targets.append(target.cpu())
            features.append(result["features"].cpu())

    probs = torch.cat(probabilities, dim=0)
    target_tensor = torch.cat(targets, dim=0)
    feature_tensor = torch.cat(features, dim=0)
    metrics = probability_summary(probs, target_tensor)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "f3_predictions.pt"
    torch.save({"probabilities": probs, "targets": target_tensor, "features": feature_tensor, "metrics": metrics}, output_path)
    print(f"wrote {output_path} metrics={metrics}")


if __name__ == "__main__":
    main()
