"""Text-conditioned multi-scale dense pixel segmentation decoder."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.text_encoder import TextFeatures


def _group_norm(channels: int, max_groups: int = 16) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualDecoderBlock(nn.Module):
    """Two-layer residual conv block preserving spatial detail and boundaries."""

    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _group_norm(channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            _group_norm(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TextConditionedDecoder(nn.Module):
    """Top-down FPN/U-Net decoder generating dense query-conditioned masks.

    Progressively fuses ``[F5, F4, F3, F2]`` (strides 32 -> 16 -> 8 -> 4), then
    incorporates stride-2 and stride-1 high-resolution spatial detail skip maps so
    object boundaries align precisely with visual edges in the input imagery.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_classes: int = 1,
        dropout: float = 0.1,
        use_boundary_head: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.use_boundary_head = bool(use_boundary_head)

        # Top-down lateral fusion & residual blocks (strides 32 -> 4)
        self.stage5 = ResidualDecoderBlock(embed_dim, dropout=dropout)
        self.stage4 = ResidualDecoderBlock(embed_dim, dropout=dropout)
        self.stage3 = ResidualDecoderBlock(embed_dim, dropout=dropout)
        self.stage2 = ResidualDecoderBlock(embed_dim, dropout=0.0)

        # Text-conditioned channel gate at stride 4
        self.text_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )

        s2_dim = max(48, embed_dim // 2)
        s1_dim = max(32, embed_dim // 4)

        # Stride 4 -> Stride 2 fusion with s2 high-res skip
        self.up_s2 = nn.Sequential(
            nn.Conv2d(embed_dim + s2_dim, s2_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(s2_dim),
            nn.SiLU(inplace=True),
        )
        self.refine_s2 = ResidualDecoderBlock(s2_dim, dropout=0.0)

        # Stride 2 -> Stride 1 fusion with s1 full-resolution skip
        self.up_s1 = nn.Sequential(
            nn.Conv2d(s2_dim + s1_dim, s1_dim, kernel_size=3, padding=1, bias=False),
            _group_norm(s1_dim),
            nn.SiLU(inplace=True),
        )
        self.refine_s1 = ResidualDecoderBlock(s1_dim, dropout=0.0)

        # Fallback projections when highres_skips is omitted
        self.no_skip_s2 = nn.Conv2d(embed_dim, s2_dim, kernel_size=3, padding=1, bias=False)
        self.no_skip_s1 = nn.Conv2d(s2_dim, s1_dim, kernel_size=3, padding=1, bias=False)

        self.mask_head = nn.Conv2d(s1_dim, num_classes, kernel_size=1)
        self.pixel_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

        if self.use_boundary_head:
            self.edge_branch = ResidualDecoderBlock(s1_dim, dropout=0.0)
            self.edge_head = nn.Conv2d(s1_dim, 1, kernel_size=1)
            self.edge_fuse = nn.Sequential(
                nn.Conv2d(s1_dim * 2, s1_dim, kernel_size=3, padding=1, bias=False),
                _group_norm(s1_dim),
                nn.SiLU(inplace=True),
                nn.Conv2d(s1_dim, s1_dim, kernel_size=3, padding=1, bias=False),
                _group_norm(s1_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.edge_branch = None
            self.edge_head = None
            self.edge_fuse = None

    def forward(
        self,
        fused_feats: List[torch.Tensor],
        text_feats: TextFeatures,
        target_size: Tuple[int, int],
        highres_skips: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode fused multi-scale features + high-res skips into dense pixel logits."""
        f2, f3, f4, f5 = fused_feats

        d5 = self.stage5(f5)
        d4 = self.stage4(
            f4 + F.interpolate(d5, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        )
        d3 = self.stage3(
            f3 + F.interpolate(d4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        )
        d2 = self.stage2(
            f2 + F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        )

        # Query-conditioned channel attention on stride-4 features
        gate = self.text_gate(text_feats.sentence_embedding).unsqueeze(-1).unsqueeze(-1)
        d2_gated = d2 * gate

        # Normalized pixel embeddings at stride-4 for contrastive alignment loss
        pixel_emb = F.normalize(self.pixel_proj(d2), dim=1)

        if highres_skips is not None and len(highres_skips) == 2:
            s1, s2 = highres_skips
            d_s2 = F.interpolate(d2_gated, size=s2.shape[-2:], mode="bilinear", align_corners=False)
            d_s2 = self.refine_s2(self.up_s2(torch.cat([d_s2, s2], dim=1)))

            d_s1 = F.interpolate(d_s2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
            d_s1 = self.refine_s1(self.up_s1(torch.cat([d_s1, s1], dim=1)))
        else:
            d_s2 = F.silu(self.no_skip_s2(F.interpolate(d2_gated, scale_factor=2, mode="bilinear", align_corners=False)))
            d_s1 = F.silu(self.no_skip_s1(F.interpolate(d_s2, scale_factor=2, mode="bilinear", align_corners=False)))

        edge_logits: Optional[torch.Tensor] = None
        if (
            self.use_boundary_head
            and self.edge_branch is not None
            and self.edge_head is not None
            and self.edge_fuse is not None
        ):
            edge_feat = self.edge_branch(d_s1)
            edge_logits = self.edge_head(edge_feat)
            edge_prob = torch.sigmoid(edge_logits)
            d_s1 = d_s1 + self.edge_fuse(torch.cat([d_s1, d_s1 * edge_prob], dim=1))

        logits = self.mask_head(d_s1)
        if logits.shape[-2:] != target_size:
            logits = F.interpolate(
                logits, size=target_size, mode="bilinear", align_corners=False
            )
            if edge_logits is not None:
                edge_logits = F.interpolate(
                    edge_logits, size=target_size, mode="bilinear", align_corners=False
                )

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "pixel_embeddings": pixel_emb,
        }
        if edge_logits is not None:
            out["edge_logits"] = edge_logits
        return out
