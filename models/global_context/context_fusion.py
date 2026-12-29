"""Global-local feature-space cross-attention and gated hierarchical fusion."""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from models.global_context.global_encoder import GlobalContextFeatures


class GlobalLocalContextFusion(nn.Module):
    """Fuses local tile semantics [P3, P4, P5] with global scene context tokens.

    Uses cross-attention where local spatial tokens query global scene tokens,
    controlled by a learnable gate initialized small so high-resolution local detail
    remains dominant while independent-tile ambiguity is reduced.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_local = nn.LayerNorm(embed_dim)
        self.norm_global = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.global_film = nn.Linear(embed_dim, embed_dim * 2)
        nn.init.zeros_(self.global_film.weight)
        nn.init.zeros_(self.global_film.bias)

        # Learnable gate starts conservative (0.25) to prevent global blur dominance
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        local_feats: List[torch.Tensor],
        global_ctx: Optional[GlobalContextFeatures],
        context_weight: float = 1.0,
    ) -> List[torch.Tensor]:
        if global_ctx is None or context_weight <= 0.0:
            return local_feats

        out = list(local_feats)
        # 1. Cross-attention on P4 (stride 16)
        p4 = out[2]
        b, c, h, w = p4.shape
        q = self.norm_local(p4.flatten(2).transpose(1, 2))
        ctx_tokens = global_ctx.context_tokens
        ctx_vec = global_ctx.global_vector
        if ctx_tokens.shape[0] == 1 and b > 1:
            ctx_tokens = ctx_tokens.expand(b, -1, -1)
            ctx_vec = ctx_vec.expand(b, -1)
        kv = self.norm_global(ctx_tokens)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv, need_weights=False)
        p4_ctx = attn_out.transpose(1, 2).reshape(b, c, h, w)
        alpha = torch.sigmoid(self.gate) * float(context_weight)
        out[2] = p4 + alpha * p4_ctx

        # 2. Gentle FiLM modulation on P5 (stride 32)
        gb = self.global_film(ctx_vec).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        out[3] = out[3] * (1.0 + alpha * gamma) + alpha * beta
        return out
