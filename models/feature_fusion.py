"""Multi-scale cross-modal feature fusion strategies for TextGeoSeg."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cross_attention import CrossModalAttention
from models.text_encoder import TextFeatures


class FiLMModulator(nn.Module):
    """Feature-wise Linear Modulation conditioned on the pooled text embedding."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, embed_dim * 2),
        )
        # Initialize close to identity transform (scale=1, shift=0)
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, feat: torch.Tensor, text_vec: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.proj(text_vec).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return feat * (1.0 + gamma) + beta


class SpatialTextCorrelationGate(nn.Module):
    """Computes cosine alignment between spatial visual features and text embedding."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.vis_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, feat: torch.Tensor, text_vec: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v = F.normalize(self.vis_proj(feat), dim=1)
        t = F.normalize(text_vec, dim=-1).unsqueeze(-1).unsqueeze(-1)
        sim = (v * t).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        gate = torch.sigmoid(self.scale * sim + self.bias)
        return feat * (0.5 + gate), sim.squeeze(1)


class MultiScaleFeatureFusion(nn.Module):
    """Fuses multi-scale visual features [P2, P3, P4, P5] with text representations.

    Supported strategies (to enable Phase 4 ablations cleanly):
    - ``film``: Text-conditioned channel modulation at every scale.
    - ``concat``: Broadcast text embedding concatenated with visual maps + 1x1 conv.
    - ``cross_attention``: Multi-head cross-attention on semantic scales [P4, P5].
    - ``hybrid``: FiLM modulation across all scales + Cross-Attention on [P4, P5]
      + cosine spatial text correlation gating.
    """

    STRATEGIES = ("film", "concat", "cross_attention", "hybrid")

    def __init__(
        self,
        strategy: str = "hybrid",
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_scales: int = 4,
    ) -> None:
        super().__init__()
        self.strategy = strategy.lower()
        if self.strategy not in self.STRATEGIES:
            raise ValueError(
                f"Unsupported fusion strategy '{strategy}'. Choose from {self.STRATEGIES}."
            )

        self.embed_dim = embed_dim
        self.num_scales = num_scales

        if self.strategy in ("film", "hybrid"):
            self.film_layers = nn.ModuleList(
                [FiLMModulator(embed_dim) for _ in range(num_scales)]
            )

        if self.strategy == "concat":
            self.concat_convs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, bias=False),
                        nn.GroupNorm(16, embed_dim),
                        nn.SiLU(inplace=True),
                    )
                    for _ in range(num_scales)
                ]
            )

        if self.strategy in ("cross_attention", "hybrid"):
            # Apply attention at lower-resolution semantic scales (strides 16 and 32)
            # to keep memory and compute tractable for high-res satellite tiles.
            self.cross_attn_p4 = CrossModalAttention(
                embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
            )
            self.cross_attn_p5 = CrossModalAttention(
                embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
            )

        if self.strategy == "hybrid":
            self.spatial_gate = SpatialTextCorrelationGate(embed_dim)

    def forward(
        self,
        visual_feats: List[torch.Tensor],
        text_feats: TextFeatures,
        return_attn: bool = False,
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """Return fused multi-scale features and optional spatial relevance map."""
        if len(visual_feats) != self.num_scales:
            raise ValueError(
                f"Expected {self.num_scales} feature scales, got {len(visual_feats)}."
            )

        fused = list(visual_feats)
        attn_map: Optional[torch.Tensor] = None

        if self.strategy == "concat":
            t_vec = text_feats.sentence_embedding
            out = []
            for conv, feat in zip(self.concat_convs, fused):
                _, _, h, w = feat.shape
                t_map = t_vec.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, w)
                out.append(conv(torch.cat([feat, t_map], dim=1)))
            return out, None

        if self.strategy in ("film", "hybrid"):
            fused = [
                film(feat, text_feats.sentence_embedding)
                for film, feat in zip(self.film_layers, fused)
            ]

        if self.strategy in ("cross_attention", "hybrid"):
            fused[2], attn_p4 = self.cross_attn_p4(
                fused[2],
                text_feats.token_embeddings,
                text_feats.attention_mask,
                return_attn=return_attn,
            )
            fused[3], attn_p5 = self.cross_attn_p5(
                fused[3],
                text_feats.token_embeddings,
                text_feats.attention_mask,
                return_attn=return_attn,
            )
            if return_attn:
                attn_map = attn_p4 if attn_p4 is not None else attn_p5

        if self.strategy == "hybrid":
            fused[2], sim_map = self.spatial_gate(
                fused[2], text_feats.sentence_embedding
            )
            if return_attn and attn_map is None:
                attn_map = sim_map

        return fused, attn_map
