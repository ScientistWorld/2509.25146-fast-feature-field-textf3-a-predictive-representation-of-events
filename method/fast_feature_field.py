"""Core Fast Feature Field modules.

This implements the method-side F3 featurizer described in Sec. 2.2 and
Materials/Methods: a multi-resolution 3D hash encoder over event coordinates
(time, y, x), trilinear interpolation, per-pixel temporal sum pooling, spatial
smoothing with ConvNeXtV2-style blocks, and a linear future-event predictor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class FastFeatureFieldConfig:
    height: int = 32
    width: int = 48
    levels: int = 4
    features_per_level: int = 2
    log2_hashmap_size: int = 15
    base_resolution: Tuple[int, int, int] = (1, 8, 8)
    finest_resolution: Tuple[int, int, int] = (8, 32, 48)
    channels: int = 32
    convnext_blocks: int = 2
    future_bins: int = 8
    drop_event_probability: float = 0.1

    @property
    def encoded_channels(self) -> int:
        return self.levels * self.features_per_level

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class HashEncoder3D(nn.Module):
    """Multi-resolution hash encoding with trilinear interpolation."""

    _PRIMES = (1_540_863, 1_250_017, 1_908_857)

    def __init__(
        self,
        levels: int,
        features_per_level: int,
        log2_hashmap_size: int,
        base_resolution: Iterable[int],
        finest_resolution: Iterable[int],
    ) -> None:
        super().__init__()
        self.levels = levels
        self.features_per_level = features_per_level
        self.table_size = 2**log2_hashmap_size
        self.register_buffer("offsets", self._corner_offsets(), persistent=False)

        base = torch.tensor(tuple(base_resolution), dtype=torch.float32)
        finest = torch.tensor(tuple(finest_resolution), dtype=torch.float32)
        if levels == 1:
            resolutions = finest[None, :]
        else:
            factors = torch.linspace(0.0, 1.0, levels)[:, None]
            resolutions = torch.exp(torch.log(base)[None, :] * (1.0 - factors) + torch.log(finest)[None, :] * factors)
        self.register_buffer("resolutions", resolutions.round().clamp_min(1).to(torch.long), persistent=False)

        self.tables = nn.ParameterList(
            [nn.Parameter(torch.empty(self.table_size, features_per_level)) for _ in range(levels)]
        )
        self.reset_parameters()

    @staticmethod
    def _corner_offsets() -> Tensor:
        return torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=torch.long,
        )

    def reset_parameters(self) -> None:
        for table in self.tables:
            nn.init.uniform_(table, -1.0e-4, 1.0e-4)

    def _hash(self, vertices: Tensor, resolution: Tensor) -> Tensor:
        """Map integer (t, y, x) vertices to embedding-table indices."""
        vertex_count = int(torch.prod(resolution + 1).item())
        if vertex_count <= self.table_size:
            stride_yx = (resolution[1] + 1) * (resolution[2] + 1)
            stride_x = resolution[2] + 1
            return vertices[:, 0] * stride_yx + vertices[:, 1] * stride_x + vertices[:, 2]

        hashed = vertices[:, 0] * self._PRIMES[0]
        hashed = torch.bitwise_xor(hashed, vertices[:, 1] * self._PRIMES[1])
        hashed = torch.bitwise_xor(hashed, vertices[:, 2] * self._PRIMES[2])
        return torch.remainder(hashed, self.table_size)

    def forward(self, coords: Tensor) -> Tensor:
        """Encode normalized event coordinates shaped [N, 3] in (time, y, x)."""
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError("coords must have shape [N, 3]")
        if coords.numel() == 0:
            return coords.new_zeros((0, self.levels * self.features_per_level))

        coords = coords.clamp(0.0, 1.0)
        per_level: List[Tensor] = []
        for level, table in enumerate(self.tables):
            resolution = self.resolutions[level]
            scaled = coords * resolution.to(coords.dtype)
            lower = torch.floor(scaled).to(torch.long)
            frac = scaled - lower.to(scaled.dtype)
            corners = torch.minimum(lower[:, None, :] + self.offsets[None, :, :], resolution.view(1, 1, 3))

            flat_corners = corners.reshape(-1, 3)
            indices = self._hash(flat_corners, resolution).reshape(coords.shape[0], 8)
            corner_features = table[indices]

            corner_frac = torch.where(self.offsets[None, :, :].bool(), frac[:, None, :], 1.0 - frac[:, None, :])
            weights = corner_frac.prod(dim=-1, keepdim=True)
            per_level.append((corner_features * weights).sum(dim=1))

        return torch.cat(per_level, dim=-1)


class GlobalResponseNorm(nn.Module):
    """ConvNeXtV2 global response normalization for channels-last tensors."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1.0e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """No-downsampling ConvNeXtV2-style smoothing block."""

    def __init__(self, channels: int, kernel_size: int = 7, expansion: int = 4) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, expansion * channels)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(expansion * channels)
        self.fc2 = nn.Linear(expansion * channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.depthwise(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2)
        return residual + x


class FastFeatureField(nn.Module):
    """F3 event featurizer and future-event predictor."""

    def __init__(self, config: FastFeatureFieldConfig) -> None:
        super().__init__()
        self.config = config
        self.hash_encoder = HashEncoder3D(
            levels=config.levels,
            features_per_level=config.features_per_level,
            log2_hashmap_size=config.log2_hashmap_size,
            base_resolution=config.base_resolution,
            finest_resolution=config.finest_resolution,
        )
        self.input_projection = nn.Conv2d(config.encoded_channels, config.channels, kernel_size=1)
        self.smoother = nn.Sequential(
            *[ConvNeXtV2Block(config.channels, kernel_size=7) for _ in range(config.convnext_blocks)]
        )
        self.predictor = nn.Conv2d(config.channels, config.future_bins, kernel_size=1)

    def pool_events(self, events: Tensor, batch_size: int | None = None, drop_probability: float = 0.0) -> Tensor:
        """Encode sparse past events and sum features per pixel.

        Events are shaped [N, 4] as (batch, normalized_time, y_pixel, x_pixel).
        The temporal sum implements Eq. (8), while spatial smoothing is handled
        by ``forward``.
        """
        if events.ndim != 2 or events.shape[-1] != 4:
            raise ValueError("events must have shape [N, 4]: batch, time, y, x")
        if batch_size is None:
            batch_size = int(events[:, 0].max().item()) + 1 if events.numel() else 1

        pooled = events.new_zeros((batch_size, self.config.encoded_channels, self.config.height, self.config.width))
        if events.numel() == 0:
            return pooled

        if self.training and drop_probability > 0.0:
            keep = torch.rand(events.shape[0], device=events.device) >= drop_probability
            events = events[keep]
            if events.numel() == 0:
                return pooled

        batch = events[:, 0].to(torch.long).clamp(0, batch_size - 1)
        y = events[:, 2].to(torch.long).clamp(0, self.config.height - 1)
        x = events[:, 3].to(torch.long).clamp(0, self.config.width - 1)
        coords = torch.stack(
            [
                events[:, 1],
                y.to(events.dtype) / max(self.config.height - 1, 1),
                x.to(events.dtype) / max(self.config.width - 1, 1),
            ],
            dim=-1,
        )
        encoded = self.hash_encoder(coords)

        flat = pooled.permute(0, 2, 3, 1).reshape(-1, self.config.encoded_channels)
        flat_index = batch * (self.config.height * self.config.width) + y * self.config.width + x
        flat.index_add_(0, flat_index, encoded)
        return flat.reshape(batch_size, self.config.height, self.config.width, self.config.encoded_channels).permute(0, 3, 1, 2)

    def featurize(self, events: Tensor, batch_size: int | None = None) -> Tensor:
        pooled = self.pool_events(events, batch_size, self.config.drop_event_probability)
        return self.smoother(self.input_projection(pooled))

    def forward(self, events: Tensor, batch_size: int | None = None) -> Dict[str, Tensor]:
        features = self.featurize(events, batch_size)
        logits = self.predictor(features)
        return {"features": features, "logits": logits}


def class_weighted_focal_loss(logits: Tensor, targets: Tensor, gamma: float = 2.0) -> Tensor:
    """Focal loss from Eq. (10) for sparse future-event voxels."""
    targets = targets.to(logits.dtype)
    event_fraction = targets.mean().detach().clamp(1.0e-4, 1.0 - 1.0e-4)
    event_weight = 1.0 - event_fraction
    probs = torch.sigmoid(logits)
    pos = event_weight * targets * (1.0 - probs).pow(gamma) * F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    neg = event_fraction * (1.0 - targets) * probs.pow(gamma) * F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    return (pos + neg).mean()
