"""Coordinate-aware local tile feature enhancer for small objects and thin structures."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class LocalTileFeatureEnhancer(nn.Module):
    """Injects normalized global tile coordinates and preserves fine stride-4/8 local edges."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        # Encodes [y0, x0, y1, x1] normalized tile bounding box in [0, 1]^4
        self.coord_mlp = nn.Sequential(
            nn.Linear(4, embed_dim // 2),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim // 2, embed_dim),
        )
        # Lightweight edge-preserving residual conv at stride 4 (P2)
        self.thin_refine = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )
        self.coord_gate = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        local_feats: List[torch.Tensor],
        tile_coords: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        out = list(local_feats)
        # Strengthen stride-4 P2 features for thin roads & small objects
        out[0] = out[0] + self.thin_refine(out[0])
        if tile_coords is not None:
            c_emb = self.coord_mlp(tile_coords).unsqueeze(-1).unsqueeze(-1)
            out[2] = out[2] + self.coord_gate * c_emb
            out[3] = out[3] + self.coord_gate * c_emb
        return out
