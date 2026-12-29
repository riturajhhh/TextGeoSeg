"""Configurable spectral input adapter supporting RGB and optional Sentinel-2 bands.

Supports RGB (B2, B3, B4) plus optional NIR (B8) and SWIR (B11, B12) bands with
missing-band masking, per-band standardization, and optional physical index augmentation
(NDWI, NDVI, MNDWI) computed strictly from actually present bands—never fabricated from RGB.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SpectralInputAdapter(nn.Module):
    """Extracts multiscale spectral features from optional non-RGB optical bands.

    Expected ``extra_bands`` tensor layout: ``(B, C_extra, H, W)`` where by default
    ``C_extra = 3`` corresponds to ``[B8 (NIR), B11 (SWIR1), B12 (SWIR2)]`` normalized
    into ``[0, 1]`` (or standardized reflectance). A ``band_mask`` of shape ``(B, C_extra)``
    indicates which bands are genuinely observed (1.0) vs absent (0.0).

    When ``rgb_images`` (3-band normalized RGB) and ``extra_bands`` are both provided,
    computes physically valid spectral indices (NDWI using Green+NIR, MNDWI using Green+SWIR1,
    NDVI using Red+NIR) ONLY for samples where the required bands are present in ``band_mask``.
    """

    def __init__(
        self,
        num_extra_bands: int = 3,
        out_dim: int = 128,
        use_spectral_indices: bool = True,
    ) -> None:
        super().__init__()
        self.num_extra_bands = num_extra_bands
        self.out_dim = out_dim
        self.use_spectral_indices = use_spectral_indices

        # Extra bands + optional 3 physical indices (NDWI, MNDWI, NDVI) + validity channel
        in_ch = num_extra_bands + (3 if use_spectral_indices else 0) + 1
        mid_dim = max(32, out_dim // 2)

        # Stride 4 stem (matches P2)
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(in_ch, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(mid_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
        )
        # Stride 8 branch (matches P3)
        self.down_s8 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
        )
        # Stride 16 branch (matches P4)
        self.down_s16 = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
        )

    @staticmethod
    def _safe_nd_index(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        return (a - b) / (a + b + eps)

    def _assemble_spectral_tensor(
        self,
        rgb_01: torch.Tensor,
        extra_bands: torch.Tensor,
        band_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = extra_bands.shape
        if c != self.num_extra_bands:
            raise ValueError(
                f"Expected {self.num_extra_bands} extra spectral bands, got {c}."
            )
        if band_mask is None:
            mask = torch.ones((b, c), device=extra_bands.device, dtype=extra_bands.dtype)
        else:
            if band_mask.shape != (b, c):
                raise ValueError(
                    f"band_mask must have shape {(b, c)}, got {tuple(band_mask.shape)}."
                )
            mask = band_mask.to(device=extra_bands.device, dtype=extra_bands.dtype)

        masked_extra = extra_bands * mask.unsqueeze(-1).unsqueeze(-1)
        has_any = (mask.sum(dim=1, keepdim=True) > 0).type_as(extra_bands)  # (B, 1)
        validity_map = has_any.unsqueeze(-1).unsqueeze(-1).expand(b, 1, h, w)

        parts: List[torch.Tensor] = [masked_extra]
        if self.use_spectral_indices:
            # rgb_01 channels: [R, G, B], extra_bands: [NIR(B8), SWIR1(B11), SWIR2(B12)]
            red = rgb_01[:, 0:1].clamp(min=0.0)
            green = rgb_01[:, 1:2].clamp(min=0.0)
            nir = masked_extra[:, 0:1].clamp(min=0.0)
            swir1 = masked_extra[:, 1:2].clamp(min=0.0) if c >= 2 else nir * 0.0

            nir_valid = mask[:, 0:1].unsqueeze(-1).unsqueeze(-1)
            swir1_valid = (
                mask[:, 1:2].unsqueeze(-1).unsqueeze(-1) if c >= 2 else nir_valid * 0.0
            )

            ndwi = self._safe_nd_index(green, nir) * nir_valid
            mndwi = self._safe_nd_index(green, swir1) * swir1_valid
            ndvi = self._safe_nd_index(nir, red) * nir_valid
            parts.extend([ndwi, mndwi, ndvi])

        parts.append(validity_map)
        return torch.cat(parts, dim=1), has_any

    def forward(
        self,
        rgb_01: torch.Tensor,
        extra_bands: Optional[torch.Tensor] = None,
        band_mask: Optional[torch.Tensor] = None,
    ) -> Optional[List[torch.Tensor]]:
        """Return multiscale spectral features [S_P2, S_P3, S_P4] or None if RGB-only."""
        if extra_bands is None:
            return None
        if band_mask is not None and not bool((band_mask > 0).any()):
            return None

        spec_in, has_any = self._assemble_spectral_tensor(rgb_01, extra_bands, band_mask)
        gate = has_any.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1, 1) zeroes out RGB-only items in mixed batch

        s4 = self.stem_s4(spec_in) * gate
        s8 = self.down_s8(s4) * gate
        s16 = self.down_s16(s8) * gate
        return [s4, s8, s16]
