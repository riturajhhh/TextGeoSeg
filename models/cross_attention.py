"""Cross-modal attention layers aligning spatial visual tokens with text tokens."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    """Multi-head cross-attention where visual spatial tokens query text embeddings.

    Visual feature maps ``(B, C, H, W)`` are flattened into ``H*W`` spatial queries,
    attend over text token keys/values ``(B, L, C)``, and are refined with residual
    LayerNorm and a position-wise feed-forward network.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.norm_v = nn.LayerNorm(embed_dim)
        self.norm_t = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)

        hidden_dim = int(embed_dim * mlp_ratio)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

        # Learnable gate starts near zero so pretrained spatial structure is preserved early in training
        self.gamma = nn.Parameter(torch.ones(1) * 0.5)

    def forward(
        self,
        visual_map: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply visual-to-text cross-attention.

        Args:
            visual_map: Tensor of shape ``(B, C, H, W)``.
            text_tokens: Tensor of shape ``(B, L, C)``.
            text_mask: Optional mask of shape ``(B, L)`` with 1 for valid tokens, 0 for padding.
            return_attn: Whether to return spatial attention weights ``(B, H, W)``.
        """
        b, c, h, w = visual_map.shape
        v_seq = visual_map.flatten(2).transpose(1, 2)  # (B, H*W, C)

        q = self.norm_v(v_seq)
        kv = self.norm_t(text_tokens)

        key_padding_mask = None
        if text_mask is not None:
            # PyTorch MultiheadAttention expects True for positions to ignore
            key_padding_mask = ~text_mask.bool()

        attn_out, attn_weights = self.attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        x = v_seq + self.gamma * self.drop_attn(attn_out)
        x = x + self.ffn(self.norm_ffn(x))

        fused_map = x.transpose(1, 2).reshape(b, c, h, w)

        spatial_attn = None
        if return_attn and attn_weights is not None:
            # Average relevance across valid text tokens for visualization
            if text_mask is not None:
                valid = text_mask.unsqueeze(1).type_as(attn_weights)
                denom = valid.sum(dim=-1).clamp(min=1e-6)
                spatial_scores = (attn_weights * valid).sum(dim=-1) / denom
            else:
                spatial_scores = attn_weights.mean(dim=-1)
            spatial_attn = spatial_scores.reshape(b, h, w)

        return fused_map, spatial_attn
