"""Token-aware spatial cross-attention and attribute-sensitive text grounding."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.cross_attention import CrossModalAttention
from models.text_encoder import TextFeatures


class TokenImportanceProjector(nn.Module):
    """Learns per-token semantic weights to distinguish object nouns, modifiers, and spatial cues."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(
        self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        logits = self.scorer(token_embeddings).squeeze(-1)  # (B, L)
        logits = logits.masked_fill(~attention_mask.bool(), -1e4)
        return torch.softmax(logits, dim=-1)  # (B, L)


class TokenAwareSpatialAttention(nn.Module):
    """Refines fine spatial features (P3/P4) using token-level text-to-pixel attention.

    Unlike pooled-vector FiLM, this preserves individual prompt words (e.g. 'residential',
    'near rivers', 'connecting settlements') so spatial regions selectively attend to
    relevant object and relational phrases.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cross_attn = CrossModalAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            mlp_ratio=1.5,
        )
        self.token_weights = TokenImportanceProjector(embed_dim)
        self.vis_norm = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(embed_dim + 1, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, 1, kernel_size=1),
        )

    def forward(
        self,
        visual_map: torch.Tensor,
        text_feats: TextFeatures,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return token-modulated spatial feature map and spatial attention map ``(B, 1, H, W)``."""
        attended, _ = self.cross_attn(
            visual_map,
            text_feats.token_embeddings,
            text_feats.attention_mask,
            return_attn=False,
        )

        # Compute per-token cosine similarity with normalized spatial pixels
        b, c, h, w = attended.shape
        v_norm = F.normalize(self.vis_norm(attended), dim=1)  # (B, C, H, W)
        t_norm = F.normalize(text_feats.token_embeddings, dim=-1)  # (B, L, C)

        # (B, L, H*W) token-pixel affinity
        token_sim = torch.bmm(t_norm, v_norm.flatten(2)).view(b, -1, h, w)
        weights = self.token_weights(
            text_feats.token_embeddings, text_feats.attention_mask
        ).view(b, -1, 1, 1)
        weighted_sim = (token_sim * weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)

        attn_logits = self.spatial_gate(torch.cat([attended, weighted_sim], dim=1))
        attn_prob = torch.sigmoid(attn_logits)
        modulated = attended * (0.5 + attn_prob)
        return modulated, attn_prob
