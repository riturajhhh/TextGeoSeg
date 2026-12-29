"""Speckle-robust Sentinel-1 SAR encoder supporting 1-band (VV) and 2-band (VV, VH) inputs."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def _gn(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def preprocess_sar_tensor(
    sar: torch.Tensor,
    band_mask: Optional[torch.Tensor] = None,
    is_db: bool = False,
) -> torch.Tensor:
    """Convert raw SAR intensity/amplitude (int16/float) into normalized log-scale channels.

    Supports both 1-band (VV) and 2-band (VV, VH) tensors by padding missing channels
    with zeros and explicitly encoding band presence without fabricating radar physics.
    """
    if sar.ndim != 4:
        raise ValueError(f"Expected 4D SAR tensor (B, C, H, W), got {tuple(sar.shape)}.")
    b, c, h, w = sar.shape
    if c not in (1, 2):
        raise ValueError(f"SAREncoder supports 1 or 2 SAR bands (VV, VH), got {c}.")

    x = sar.float()
    if not is_db:
        # Log-dB compression handles wide dynamic range of radar backscatter & speckle
        x = torch.sign(x) * torch.log1p(x.abs())

    # Per-sample, per-channel robust standardization (zero-mean, unit-variance clamped)
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
    x = ((x - mean) / std).clamp(-4.0, 4.0) / 4.0  # scaled roughly to [-1, 1]

    if c == 1:
        pad = torch.zeros((b, 1, h, w), device=x.device, dtype=x.dtype)
        x = torch.cat([x, pad], dim=1)
        if band_mask is None:
            band_mask = torch.tensor([1.0, 0.0], device=x.device, dtype=x.dtype).expand(b, 2)
    elif band_mask is None:
        band_mask = torch.ones((b, 2), device=x.device, dtype=x.dtype)

    x = x * band_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
    return x


class SpeckleRobustBlock(nn.Module):
    """Residual block combining 3x3 local conv and dilated 3x3 context to suppress SAR speckle."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.proj = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _gn(out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            _gn(out_ch),
            nn.SiLU(inplace=True),
        )
        # Parallel standard + dilated 3x3 reduces granular multiplicative speckle noise
        self.conv2_local = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.conv2_dil = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, padding=2, dilation=2, bias=False
        )
        self.norm2 = _gn(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm2(0.5 * (self.conv2_local(h) + self.conv2_dil(h)))
        return self.act(self.proj(x) + h)


class SAREncoder(nn.Module):
    """Dedicated radar feature extractor producing multiscale [P2, P3, P4, P5] & [S1, S2].

    Matches the exact spatial strides [4, 8, 16, 32] and [1, 2] of ImageEncoder so
    optical and SAR representations can be aligned and fused in shared semantic space.
    """

    def __init__(self, out_dim: int = 128, is_db: bool = False) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.is_db = is_db

        s1_dim = max(32, out_dim // 4)
        s2_dim = max(48, out_dim // 2)

        # Stride 1 speckle-smoothing stem (5x5 avg-like receptive field + 3x3 conv)
        self.s1_stem = nn.Sequential(
            nn.Conv2d(2, s1_dim, kernel_size=5, padding=2, bias=False),
            _gn(s1_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(s1_dim, s1_dim, kernel_size=3, padding=1, bias=False),
            _gn(s1_dim),
            nn.SiLU(inplace=True),
        )
        self.s2_stage = SpeckleRobustBlock(s1_dim, s2_dim, stride=2)
        self.p2_stage = SpeckleRobustBlock(s2_dim, out_dim, stride=2)  # stride 4
        self.p3_stage = SpeckleRobustBlock(out_dim, out_dim, stride=2)  # stride 8
        self.p4_stage = SpeckleRobustBlock(out_dim, out_dim, stride=2)  # stride 16
        self.p5_stage = SpeckleRobustBlock(out_dim, out_dim, stride=2)  # stride 32

    def forward_with_highres(
        self,
        sar: torch.Tensor,
        sar_band_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        x = preprocess_sar_tensor(sar, band_mask=sar_band_mask, is_db=self.is_db)
        s1 = self.s1_stem(x)
        s2 = self.s2_stage(s1)
        p2 = self.p2_stage(s2)
        p3 = self.p3_stage(p2)
        p4 = self.p4_stage(p3)
        p5 = self.p5_stage(p4)
        return [p2, p3, p4, p5], [s1, s2]

    def forward(
        self,
        sar: torch.Tensor,
        sar_band_mask: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        feats, _ = self.forward_with_highres(sar, sar_band_mask=sar_band_mask)
        return feats
