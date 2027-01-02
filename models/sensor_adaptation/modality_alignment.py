"""Cross-modal semantic alignment between paired Optical and SAR representations."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityAdapter(nn.Module):
    """Sensor-conditioned normalization and shared semantic projection."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(16, embed_dim), embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return feat + self.adapter(feat)


class CrossModalSensorAlignment(nn.Module):
    """Projects optical and SAR multiscale maps into an aligned semantic space."""

    def __init__(self, embed_dim: int = 128, num_scales: int = 4) -> None:
        super().__init__()
        self.opt_adapters = nn.ModuleList(
            [ModalityAdapter(embed_dim) for _ in range(num_scales)]
        )
        self.sar_adapters = nn.ModuleList(
            [ModalityAdapter(embed_dim) for _ in range(num_scales)]
        )
        self.opt_proj = nn.Linear(embed_dim, embed_dim)
        self.sar_proj = nn.Linear(embed_dim, embed_dim)

    def align_optical(self, feats: List[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        adapted = [adp(f) for adp, f in zip(self.opt_adapters, feats)]
        pooled = adapted[2].mean(dim=(-2, -1)) + adapted[3].mean(dim=(-2, -1))
        emb = F.normalize(self.opt_proj(0.5 * pooled), dim=-1)
        return adapted, emb

    def align_sar(self, feats: List[torch.Tensor]) -> Tuple[List[torch.Tensor], torch.Tensor]:
        adapted = [adp(f) for adp, f in zip(self.sar_adapters, feats)]
        pooled = adapted[2].mean(dim=(-2, -1)) + adapted[3].mean(dim=(-2, -1))
        emb = F.normalize(self.sar_proj(0.5 * pooled), dim=-1)
        return adapted, emb


class OpticalSARContrastiveLoss(nn.Module):
    """Symmetric InfoNCE alignment loss on geographically paired optical-SAR observations."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        opt_emb: torch.Tensor,
        sar_emb: torch.Tensor,
        pair_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            opt_emb = opt_emb.float()
            sar_emb = sar_emb.float()
            if pair_valid_mask is not None:
                valid = pair_valid_mask.bool()
                if valid.sum() < 2:
                    if valid.sum() == 1:
                        return (1.0 - (opt_emb[valid] * sar_emb[valid]).sum(dim=-1)).mean()
                    return opt_emb.sum() * 0.0
                opt_emb = opt_emb[valid]
                sar_emb = sar_emb[valid]

            if opt_emb.shape[0] < 2:
                return (1.0 - (opt_emb * sar_emb).sum(dim=-1)).mean()

            logits = (F.normalize(opt_emb, dim=-1) @ F.normalize(sar_emb, dim=-1).T) / self.temperature
            labels = torch.arange(logits.shape[0], device=logits.device)
            return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
