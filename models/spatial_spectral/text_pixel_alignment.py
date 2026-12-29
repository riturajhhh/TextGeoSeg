"""Text-pixel alignment head for fine-grained contrastive & spatial supervision."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.text_encoder import TextFeatures


class TextPixelAlignmentHead(nn.Module):
    """Projects dense decoder features into a normalized text-aligned embedding space."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.3026))  # log(10.0)

    def forward(
        self, feat_map: torch.Tensor, text_feats: TextFeatures
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (normalized pixel embeddings, pixel-text similarity logits)."""
        pix_emb = F.normalize(self.proj(feat_map), dim=1)  # (B, D, H, W)
        t_vec = F.normalize(text_feats.sentence_embedding, dim=-1).unsqueeze(-1).unsqueeze(-1)
        scale = self.logit_scale.exp().clamp(max=50.0)
        sim_logits = (pix_emb * t_vec).sum(dim=1, keepdim=True) * scale
        return pix_emb, sim_logits
