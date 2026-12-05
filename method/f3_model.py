"""Fast Feature Field (F3) components, following the paper and its official code.

Paper Sec. 2.2 / Materials and Methods, official config
``confs/ff/modeloptions/1280x720x20_patchff_ds1_small.yml``:

* phi: multi-resolution hash encoder over event coordinates (x, y, t); L = 4
  levels, F = 2 features per level, resolutions in a geometric progression from
  the coarsest to the finest grid; levels whose grid fits the table are indexed
  directly, finer levels are hashed (as in the official encoder). Trilinear
  interpolation of the 8 enclosing vertices.
* Deep-set pooling: encodings of all past events at a pixel are summed over
  time, giving an (L*F)-channel image (Eq. 8).
* rho: two stages of three ConvNeXt V2 blocks (7x7 depthwise kernels, 32
  channels, bottleneck 2, LayerNorm, GRN) with 1x1 stems and no downsampling;
  receptive field 37x37 (Materials and Methods: "Omega_u = 37x37", "~38K
  trainable parameters").
* psi: a linear (1x1) layer predicting every future time bin from F3(t, u).
* Loss: class-weighted focal loss, Eq. (10), gamma = 2, with the official
  per-sample weight alpha = 1 - (fraction of future voxels with events) on
  event voxels.

Scaled to this gym: 48x48 crops, 6 past / 6 future bins. The hash grid keeps
the official ratios (finest spatial grid = frame / 4, finest temporal grid ~
one cell per past bin). The table size follows the paper's own sizing rule:
at HD its 2^19 entries just hold the finest level's dense grid
(181 x 321 x 9 = 522,909 vertices); here the finest grid has 13 x 13 x 7 =
1,183 vertices, so the table has 2^11 = 2,048 entries per level (every level
is indexed directly, as the paper's finest level nearly is). A larger table
would only add entries no coordinate ever reaches.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class F3Config:
    height: int = 48
    width: int = 48
    past_bins: int = 6
    future_bins: int = 6
    levels: int = 4
    features_per_level: int = 2
    log2_hash_size: int = 11
    coarsest_resolution: tuple[int, int, int] = (2, 2, 1)  # (x, y, t)
    finest_resolution: tuple[int, int, int] = (12, 12, 6)  # (x, y, t)
    channels: int = 32
    blocks_per_stage: int = 3
    stages: int = 2
    kernel_size: int = 7
    bottleneck: int = 2


_PRIMES = (1, 2654435761, 805459861)


class HashGridEncoder(nn.Module):
    """Multi-resolution hash encoding of event coordinates (x, y, t) in [0, 1]^3."""

    def __init__(self, cfg: F3Config):
        super().__init__()
        self.cfg = cfg
        self.table_size = 1 << cfg.log2_hash_size
        coarse = torch.tensor(cfg.coarsest_resolution, dtype=torch.float64)
        fine = torch.tensor(cfg.finest_resolution, dtype=torch.float64)
        if cfg.levels == 1:
            res = coarse[None]
        else:
            growth = (torch.log(fine) - torch.log(coarse)) / (cfg.levels - 1)
            res = torch.exp(torch.log(coarse)[None] + torch.arange(cfg.levels, dtype=torch.float64)[:, None] * growth[None])
        res = (res + 1e-6).floor().long().clamp_min(1)  # official: geometric progression cast to int
        vertices = (res + 1).prod(dim=1)
        self.register_buffer("resolutions", res, persistent=False)  # [L, 3] (x, y, t)
        self.register_buffer("direct", vertices <= self.table_size, persistent=False)  # [L]
        offsets = torch.tensor([[dx, dy, dt] for dx in (0, 1) for dy in (0, 1) for dt in (0, 1)], dtype=torch.long)
        self.register_buffer("corner_offsets", offsets, persistent=False)  # [8, 3]
        self.register_buffer("primes", torch.tensor(_PRIMES, dtype=torch.long), persistent=False)
        table = torch.empty(cfg.levels, self.table_size, cfg.features_per_level).uniform_(-1e-4, 1e-4)
        self.table = nn.Parameter(table)

    @property
    def out_dim(self) -> int:
        return self.cfg.levels * self.cfg.features_per_level

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        """xyt: [N, 3] normalized coordinates in [0, 1]. Returns [N, L*F]."""
        n = xyt.shape[0]
        res = self.resolutions  # [L, 3]
        scaled = xyt[:, None, :] * res[None].to(xyt.dtype)  # [N, L, 3]
        base = scaled.floor().long()
        corners = torch.minimum(base[:, :, None, :] + self.corner_offsets[None, None], res[None, :, None, :])  # [N,L,8,3]
        weights = (1.0 - (corners.to(xyt.dtype) - scaled[:, :, None, :]).abs()).prod(dim=-1)  # [N, L, 8]
        stride_y = res[:, 0] + 1
        stride_t = (res[:, 0] + 1) * (res[:, 1] + 1)
        direct_idx = corners[..., 0] + corners[..., 1] * stride_y[None, :, None] + corners[..., 2] * stride_t[None, :, None]
        hashed = (corners[..., 0] * self.primes[0]) ^ (corners[..., 1] * self.primes[1]) ^ (corners[..., 2] * self.primes[2])
        idx = torch.where(self.direct[None, :, None], direct_idx, hashed) % self.table_size  # [N, L, 8]
        level = torch.arange(self.cfg.levels, device=xyt.device)[None, :, None].expand_as(idx)
        feats = self.table[level, idx]  # [N, L, 8, F]
        out = (weights[..., None] * feats).sum(dim=2)  # [N, L, F]
        return out.reshape(n, -1)


class LayerNorm2d(nn.Module):
    """LayerNorm over channels at every pixel of a [B, C, H, W] tensor."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt V2), channels-last input."""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class Block(nn.Module):
    """ConvNeXt V2 block (official f3.utils.Block)."""

    def __init__(self, dim: int, kernel_size: int = 7, bottleneck: int = 2):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, bottleneck * dim)
        self.act = nn.GELU()
        self.grn = GRN(bottleneck * dim)
        self.pwconv2 = nn.Linear(bottleneck * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.pwconv2(self.grn(self.act(self.pwconv1(self.norm(x)))))
        return residual + x.permute(0, 3, 1, 2)


class FastFeatureField(nn.Module):
    def __init__(self, cfg: F3Config = F3Config()):
        super().__init__()
        self.cfg = cfg
        self.encoder = HashGridEncoder(cfg)
        in_channels = self.encoder.out_dim
        c = cfg.channels
        self.stems = nn.ModuleList()
        self.stages = nn.ModuleList()
        for s in range(cfg.stages):
            if s == 0:
                self.stems.append(nn.Sequential(nn.Conv2d(in_channels, c, 1), LayerNorm2d(c)))
            else:
                self.stems.append(nn.Sequential(LayerNorm2d(c), nn.Conv2d(c, c, 1)))
            self.stages.append(nn.Sequential(*[Block(c, cfg.kernel_size, cfg.bottleneck) for _ in range(cfg.blocks_per_stage)]))
        self.head = nn.Conv2d(c, cfg.future_bins, 1)  # psi: linear dynamics head
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def event_coordinates(self, past: torch.Tensor):
        """Nonzero voxels of past [B, T, H, W] -> (batch, y, x) indices and normalized (x, y, t)."""
        coords = past.nonzero(as_tuple=False)  # [N, 4] (b, t, y, x)
        cfg = self.cfg
        xyt = torch.stack(
            [
                (coords[:, 3].float() + 0.5) / cfg.width,
                (coords[:, 2].float() + 0.5) / cfg.height,
                (coords[:, 1].float() + 0.5) / cfg.past_bins,
            ],
            dim=1,
        )
        return coords, xyt

    def pooled_encoding(self, past: torch.Tensor) -> torch.Tensor:
        """Deep-set pooling (Eq. 8): sum of event encodings at each pixel -> [B, L*F, H, W]."""
        b, _, h, w = past.shape
        coords, xyt = self.event_coordinates(past)
        out = torch.zeros(b * h * w, self.encoder.out_dim, device=past.device, dtype=torch.float32)
        if coords.shape[0] > 0:
            values = past[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]].float()
            emb = self.encoder(xyt) * values[:, None]
            flat = coords[:, 0] * (h * w) + coords[:, 2] * w + coords[:, 3]
            out.index_add_(0, flat, emb)
        return out.view(b, h, w, -1).permute(0, 3, 1, 2).contiguous()

    def features(self, past: torch.Tensor) -> torch.Tensor:
        """F3(t, u): the 32-channel feature field."""
        x = self.pooled_encoding(past)
        for stem, stage in zip(self.stems, self.stages):
            x = stage(stem(x))
        return x

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        """Future-event logits [B, future_bins, H, W]."""
        return self.head(self.features(past))


def focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Eq. (10) as in the official VoxelFocalLoss: alpha = 1 - event fraction (per sample) on events."""
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    alpha = 1.0 - targets.mean(dim=(1, 2, 3), keepdim=True)
    weight = alpha * targets + (1 - alpha) * (1 - targets)
    return (bce * (1 - p_t).pow(gamma) * weight).mean()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
