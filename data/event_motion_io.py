"""Standard-library I/O helpers for the synthetic event-motion benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REQUIRED_SAMPLE_KEYS = {
    "sample_id",
    "split",
    "height",
    "width",
    "past_bins",
    "future_bins",
    "past_events",
    "past_voxel",
    "future_event_grid",
    "flow",
    "flow_mask",
}


def dataset_root(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def split_dir(root: str | Path, split: str) -> Path:
    return dataset_root(root) / split


def list_samples(root: str | Path, split: str) -> list[Path]:
    return sorted(split_dir(root, split).glob("*.json"))


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")


def load_sample(path: str | Path) -> dict[str, Any]:
    sample = load_json(path)
    missing = REQUIRED_SAMPLE_KEYS.difference(sample)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing required keys: {names}")
    return sample


def sample_id(sample: dict[str, Any]) -> str:
    return str(sample["sample_id"])


def write_manifest(root: str | Path, manifest: dict[str, Any]) -> None:
    write_json(dataset_root(root) / "manifest.json", manifest)


def read_manifest(root: str | Path) -> dict[str, Any]:
    return load_json(dataset_root(root) / "manifest.json")

