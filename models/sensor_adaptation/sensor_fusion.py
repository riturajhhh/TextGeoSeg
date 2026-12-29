"""Text-conditioned modality fusion supporting optical-only, SAR-only, and paired optical+SAR."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models.text_encoder import TextFeatures


class TextConditionedSensorFusion(nn.Module):
    """Computes F_joint = alpha_optical * F_optical + alpha_sar * F_sar with missing-modality safety.

    Gate weights depend on BOTH the natural-language query embedding and available sensor
    features, strictly masking unavailable modalities so optical-only or SAR-only passes
    work cleanly without collapsing representations.
    """

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.SiLU(inplace=True),
            nn.Linear(embed_dim, 2),
        )

    def _compute_alphas(
        self,
        text_vec: torch.Tensor,
        opt_feats: Optional[List[torch.Tensor]],
        sar_feats: Optional[List[torch.Tensor]],
        has_optical: Optional[torch.Tensor],
        has_sar: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = text_vec.shape[0]
        device = text_vec.device
        dtype = text_vec.dtype

        if opt_feats is None and sar_feats is None:
            raise ValueError("At least one sensor modality (optical or SAR) must be provided.")

        opt_vec = (
            opt_feats[2].mean(dim=(-2, -1))
            if opt_feats is not None
            else torch.zeros((b, text_vec.shape[1]), device=device, dtype=dtype)
        )
        sar_vec = (
            sar_feats[2].mean(dim=(-2, -1))
            if sar_feats is not None
            else torch.zeros((b, text_vec.shape[1]), device=device, dtype=dtype)
        )

        raw_logits = self.gate_mlp(torch.cat([text_vec, opt_vec, sar_vec], dim=-1))  # (B, 2)
        opt_avail = (
            has_optical.bool()
            if has_optical is not None
            else torch.full((b,), opt_feats is not None, device=device, dtype=torch.bool)
        )
        sar_avail = (
            has_sar.bool()
            if has_sar is not None
            else torch.full((b,), sar_feats is not None, device=device, dtype=torch.bool)
        )
        avail = torch.stack([opt_avail, sar_avail], dim=-1)  # (B, 2)
        if not bool(avail.any(dim=-1).all()):
            raise ValueError("Every sample in batch must have at least one available modality.")

        masked_logits = raw_logits.masked_fill(~avail, -1e4)
        alphas = torch.softmax(masked_logits, dim=-1)
        return alphas[:, 0].view(b, 1, 1, 1), alphas[:, 1].view(b, 1, 1, 1)

    def forward(
        self,
        text_feats: TextFeatures,
        opt_feats: Optional[List[torch.Tensor]] = None,
        sar_feats: Optional[List[torch.Tensor]] = None,
        opt_skips: Optional[List[torch.Tensor]] = None,
        sar_skips: Optional[List[torch.Tensor]] = None,
        has_optical: Optional[torch.Tensor] = None,
        has_sar: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor]]:
        alpha_opt, alpha_sar = self._compute_alphas(
            text_feats.sentence_embedding,
            opt_feats,
            sar_feats,
            has_optical,
            has_sar,
        )

        ref_feats = opt_feats if opt_feats is not None else sar_feats
        assert ref_feats is not None
        fused_feats: List[torch.Tensor] = []
        for idx in range(len(ref_feats)):
            f_o = opt_feats[idx] if opt_feats is not None else torch.zeros_like(ref_feats[idx])
            f_s = sar_feats[idx] if sar_feats is not None else torch.zeros_like(ref_feats[idx])
            fused_feats.append(alpha_opt * f_o + alpha_sar * f_s)

        fused_skips: Optional[List[torch.Tensor]] = None
        ref_skips = opt_skips if opt_skips is not None else sar_skips
        if ref_skips is not None:
            fused_skips = []
            for idx in range(len(ref_skips)):
                s_o = opt_skips[idx] if opt_skips is not None else torch.zeros_like(ref_skips[idx])
                s_s = sar_skips[idx] if sar_skips is not None else torch.zeros_like(ref_skips[idx])
                fused_skips.append(alpha_opt * s_o + alpha_sar * s_s)

        return fused_feats, fused_skips, (alpha_opt.squeeze(), alpha_sar.squeeze())
