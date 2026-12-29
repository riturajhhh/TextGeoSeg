"""Global scene encoder extracting macro geographic context from full satellite imagery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GlobalContextFeatures:
    """Compact global scene representation shared across all local tiles of an image."""

    context_tokens: torch.Tensor  # (B, N_g, D)
    global_vector: torch.Tensor  # (B, D)


class GlobalSceneEncoder(nn.Module):
    """Pools multiscale features from a downsampled full scene into context tokens.

    Extracts macro structure (river basins, urban/rural layout, agricultural belts)
    at a fixed 8x8 spatial grid (64 tokens) with 2D sinusoidal/learned position embeddings,
    never replacing local high-resolution boundaries.
    """

    def __init__(self, embed_dim: int = 128, grid_size: int = 8) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, grid_size * grid_size, embed_dim) * 0.02
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, global_fpn_feats: List[torch.Tensor]) -> GlobalContextFeatures:
        """Build global context tokens from [P2, P3, P4, P5] of the full scene."""
        p4, p5 = global_fpn_feats[2], global_fpn_feats[3]
        p5_up = F.interpolate(p5, size=p4.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.proj(torch.cat([p4, p5_up], dim=1))
        pooled = F.adaptive_avg_pool2d(fused, (self.grid_size, self.grid_size))
        tokens = pooled.flatten(2).transpose(1, 2)  # (B, G*G, D)
        tokens = self.norm(tokens + self.pos_embed)
        global_vec = F.normalize(tokens.mean(dim=1), dim=-1)
        return GlobalContextFeatures(context_tokens=tokens, global_vector=global_vec)
