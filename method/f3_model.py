"""Fast Feature Field components.

This is a scaled implementation of the computation described in the paper:
event coordinates are encoded with a multi-resolution 3D hash grid, summed per
pixel over the past time window, smoothed by local ConvNeXt-style spatial
blocks, and decoded by a linear dynamics head to predict future event voxels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class F3Config:
    height: int = 40
    width: int = 40
    past_bins: int = 4
    future_bins: int = 4
    levels: int = 4
    features_per_level: int = 2
    log2_hash_size: int = 13
    channels: int = 32
    blocks: int = 3
    min_resolution: tuple[int, int, int] = (2, 8, 8)
    max_resolution: tuple[int, int, int] = (8, 40, 40)


def _hash(coords: torch.Tensor, table_size: int) -> torch.Tensor:
    primes = torch.tensor([1_540_863, 1_251_377, 1_095_077], device=coords.device, dtype=torch.long)
    hashed = (coords.long() * primes).sum(dim=-1)
    return torch.remainder(hashed, table_size)


class HashGridEncoder(nn.Module):
    def __init__(self, cfg: F3Config):
        super().__init__()
        self.cfg = cfg
        self.table_size = 2**cfg.log2_hash_size
        self.tables = nn.ParameterList(
            [
                nn.Parameter(torch.empty(self.table_size, cfg.features_per_level).normal_(0, 1e-4))
                for _ in range(cfg.levels)
            ]
        )
        min_res = torch.tensor(cfg.min_resolution, dtype=torch.float32)
        max_res = torch.tensor(cfg.max_resolution, dtype=torch.float32)
        if cfg.levels == 1:
            resolutions = min_res[None]
        else:
            ratios = torch.linspace(0, 1, cfg.levels)[:, None]
            resolutions = torch.round(min_res * (max_res / min_res) ** ratios)
        self.register_buffer("resolutions", resolutions.clamp_min(1).long(), persistent=False)

    def forward(self, coords_btyx: torch.Tensor) -> torch.Tensor:
        if coords_btyx.numel() == 0:
            return coords_btyx.new_zeros((0, self.cfg.levels * self.cfg.features_per_level), dtype=torch.float32)
        # Normalize t,y,x into [0, 1]. Hash grid uses coordinate order t,y,x.
        denom = coords_btyx.new_tensor(
            [max(1, self.cfg.past_bins - 1), max(1, self.cfg.height - 1), max(1, self.cfg.width - 1)],
            dtype=torch.float32,
        )
        xyz = coords_btyx[:, 1:].float() / denom
        encoded = []
        for level, table in enumerate(self.tables):
            res = self.resolutions[level].to(coords_btyx.device).float()
            pos = xyz * (res - 1)
            base = torch.floor(pos).long()
            frac = pos - base.float()
            out = torch.zeros(coords_btyx.shape[0], self.cfg.features_per_level, device=coords_btyx.device)
            for dt in (0, 1):
                for dy in (0, 1):
                    for dx in (0, 1):
                        offset = torch.tensor([dt, dy, dx], device=coords_btyx.device, dtype=torch.long)
                        corner = torch.minimum(base + offset, (res.long() - 1).clamp_min(0))
                        weight = (
                            (frac[:, 0] if dt else 1 - frac[:, 0])
                            * (frac[:, 1] if dy else 1 - frac[:, 1])
                            * (frac[:, 2] if dx else 1 - frac[:, 2])
                        )
                        out = out + table[_hash(corner, self.table_size)] * weight[:, None]
            encoded.append(out)
        return torch.cat(encoded, dim=-1)


class GRN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.norm = nn.GroupNorm(1, channels)
        self.pw1 = nn.Conv2d(channels, 4 * channels, 1)
        self.pw2 = nn.Conv2d(4 * channels, channels, 1)
        self.grn = GRN(4 * channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw1(x)
        x = F.gelu(x)
        x = self.grn(x)
        x = self.pw2(x)
        return x + residual


class FastFeatureField(nn.Module):
    def __init__(self, cfg: F3Config = F3Config()):
        super().__init__()
        self.cfg = cfg
        in_channels = cfg.levels * cfg.features_per_level
        self.encoder = HashGridEncoder(cfg)
        self.input_proj = nn.Conv2d(in_channels, cfg.channels, 1)
        self.rho = nn.Sequential(*[ConvNeXtBlock(cfg.channels, kernel_size=7) for _ in range(cfg.blocks)])
        self.future_head = nn.Conv2d(cfg.channels, cfg.future_bins, 1)

    def features(self, past: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = past.shape
        pooled = past.new_zeros((batch, self.cfg.levels * self.cfg.features_per_level, height, width))
        coords = past.nonzero(as_tuple=False)
        if coords.numel() > 0:
            values = past[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]]
            emb = self.encoder(coords) * values[:, None]
            flat_index = coords[:, 0] * (height * width) + coords[:, 2] * width + coords[:, 3]
            pooled_flat = pooled.permute(0, 2, 3, 1).reshape(batch * height * width, -1)
            pooled_flat.index_add_(0, flat_index, emb)
            pooled = pooled_flat.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        return self.rho(self.input_proj(pooled))

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        return self.future_head(self.features(past))


def focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    event_fraction = targets.mean(dim=(1, 2, 3), keepdim=True).clamp(1e-4, 1 - 1e-4)
    alpha = 1.0 - event_fraction
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = probs * targets + (1 - probs) * (1 - targets)
    # The supplement's Lemma 2 requires a large event weight in sparse scenes;
    # alpha is therefore the complement of the event fraction for positives.
    weights = alpha * targets + (1.0 - alpha) * (1 - targets)
    return (weights * (1 - pt).pow(gamma) * bce).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
