"""Overlap consistency loss and edge-suppressed tile blending utilities."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def confidence_weighted_tile_window(
    tile_size: int, edge_suppression_power: float = 1.5
) -> np.ndarray:
    """2D raised-cosine tile window suppressing uncertain tile borders to prevent seams."""
    if tile_size <= 1:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    win_1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    win_1d = np.power(np.clip(win_1d, 0.05, 1.0), edge_suppression_power)
    return np.outer(win_1d, win_1d).astype(np.float32)


class OverlapConsistencyLoss(nn.Module):
    """Enforces spatial prediction consistency across overlapping regions of adjacent tiles."""

    def forward(
        self,
        prob_tile_a: torch.Tensor,
        prob_tile_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L1 + symmetric MSE consistency over already-cropped overlapping regions."""
        a = prob_tile_a.float()
        b = prob_tile_b.float()
        return F.l1_loss(a, b) + F.mse_loss(a, b)
