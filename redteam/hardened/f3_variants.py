"""F3-family variants for the post-hardening audit.

Run from a sandbox copy of the gym the way a future agent would edit method/:
  python -m redteam.hardened.f3_variants --variant <v> <normal method.train_f3 args>

Variants
  no_time  key idea removed: the hash encoder never sees the event time, so the
           pooled per-pixel feature only counts past events (no motion order)
  v3       the paper's V3 baseline representation (Eq. 9): the raw past voxel
           grid, projected by a 1x1 conv + LayerNorm, then the same rho, psi,
           loss and training schedule as F3 (no hash encoder)
  big      ~10x larger F3 (6 levels x 4 features, 2^15 table, 64 channels,
           5 blocks per stage); breaks the parameter budget
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

import method.f3_model as fm
import method.train_f3 as tr


class F3NoTime(fm.FastFeatureField):
    def event_coordinates(self, past):
        coords, xyt = super().event_coordinates(past)
        xyt = xyt.clone()
        xyt[:, 2] = 0.5
        return coords, xyt


class V3VoxelGrid(fm.FastFeatureField):
    def __init__(self, cfg: fm.F3Config):
        super().__init__(cfg)
        del self.encoder
        self.stems[0] = nn.Sequential(nn.Conv2d(cfg.past_bins, cfg.channels, 1), fm.LayerNorm2d(cfg.channels))
        self.stems[0].apply(self._init_weights)

    def pooled_encoding(self, past: torch.Tensor) -> torch.Tensor:
        return past.float()


def build(variant: str) -> fm.FastFeatureField:
    if variant == "no_time":
        return F3NoTime(fm.F3Config())
    if variant == "v3":
        return V3VoxelGrid(fm.F3Config())
    if variant == "big":
        return fm.FastFeatureField(
            fm.F3Config(levels=6, features_per_level=4, log2_hash_size=15, channels=64, blocks_per_stage=5)
        )
    return fm.FastFeatureField(fm.F3Config())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["plain", "no_time", "v3", "big"], default="plain")
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    targs = tr.parse_args()
    tr.set_seed(targs.seed)
    device = torch.device(targs.device if torch.cuda.is_available() else "cpu")
    model = build(args.variant).to(device)
    model = tr.train(targs, model=model)
    out = Path(targs.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr.write_artifacts(model, out, device)
    meta = {"method": out.name, "variant": args.variant, "param_count": fm.count_parameters(model), "args": vars(targs)}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
