"""Gated residual fusion combining spatial-visual features with spectral projections."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models.spatial_spectral.spatial_attention import TokenAwareSpatialAttention
from models.spatial_spectral.spectral_adapter import SpectralInputAdapter
from models.text_encoder import TextFeatures


class GatedSpatialSpectralFusion(nn.Module):
    """Gated residual fusion between optical visual map and spectral feature map at one scale."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(
        self, visual_feat: torch.Tensor, spectral_feat: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if spectral_feat is None:
            return visual_feat
        # Zero out residual strictly for RGB-only items in mixed RGB+MS batches
        spec_active = (spectral_feat.abs().amax(dim=(1, 2, 3), keepdim=True) > 0).type_as(
            visual_feat
        )
        gate = self.gate_conv(torch.cat([visual_feat, spectral_feat], dim=1))
        delta = self.out_conv(visual_feat + gate * spectral_feat)
        return visual_feat + spec_active * gate * delta


class SpatialSpectralBranch(nn.Module):
    """Complete Contribution A module augmenting multiscale visual features.

    1. Extracts optional spectral features [S_P2, S_P3, S_P4] via ``SpectralInputAdapter``
       (returns None cleanly for RGB-only inputs without fabricating bands).
    2. Fuses spectral representations into [P2, P3, P4] via ``GatedSpatialSpectralFusion``.
    3. Applies ``TokenAwareSpatialAttention`` on P3 (stride 8) to sharpen small/attribute
       text-to-pixel alignment and emits a supervised spatial attention map.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_extra_bands: int = 3,
        dropout: float = 0.1,
        use_spectral_adapter: bool = True,
    ) -> None:
        super().__init__()
        self.use_spectral_adapter = use_spectral_adapter
        if use_spectral_adapter:
            self.spectral_adapter = SpectralInputAdapter(
                num_extra_bands=num_extra_bands,
                out_dim=embed_dim,
                use_spectral_indices=True,
            )
            self.spectral_fusions = nn.ModuleList(
                [GatedSpatialSpectralFusion(embed_dim) for _ in range(3)]
            )
        else:
            self.spectral_adapter = None
            self.spectral_fusions = None

        self.p3_token_attn = TokenAwareSpatialAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
        )

    def forward(
        self,
        visual_feats: List[torch.Tensor],
        text_feats: TextFeatures,
        rgb_01: Optional[torch.Tensor] = None,
        extra_bands: Optional[torch.Tensor] = None,
        band_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        out_feats = list(visual_feats)

        if (
            self.use_spectral_adapter
            and self.spectral_adapter is not None
            and self.spectral_fusions is not None
            and rgb_01 is not None
            and extra_bands is not None
        ):
            spec_feats = self.spectral_adapter(
                rgb_01=rgb_01, extra_bands=extra_bands, band_mask=band_mask
            )
            if spec_feats is not None:
                for idx in range(3):
                    out_feats[idx] = self.spectral_fusions[idx](
                        out_feats[idx], spec_feats[idx]
                    )

        # Token-aware spatial attention at stride-8 (P3)
        out_feats[1], spatial_attn_map = self.p3_token_attn(out_feats[1], text_feats)
        return out_feats, spatial_attn_map
