"""M2: label-free test-time view ensembling at the mask-probability level.

Only spatial-involution views (identity and flips) are used so the inverse
transform is exact and no interpolation artefacts are introduced.
"""

from __future__ import annotations

from typing import Tuple

import torch

VIEWS: Tuple[str, ...] = ("identity", "hflip", "vflip", "hvflip")


def available_views(mode: str = "flips") -> Tuple[str, ...]:
    """Return the configured list of test-time views."""
    mode = (mode or "none").lower()
    if mode in ("none", "off", "identity"):
        return ("identity",)
    if mode == "flips":
        return VIEWS
    raise ValueError(f"Unknown view mode: {mode!r}")


def apply_view(x: torch.Tensor, view: str) -> torch.Tensor:
    """Apply a spatial view to a tensor with trailing (H, W) dimensions."""
    if view == "identity":
        return x
    if view == "hflip":
        return torch.flip(x, dims=(-1,))
    if view == "vflip":
        return torch.flip(x, dims=(-2,))
    if view == "hvflip":
        return torch.flip(x, dims=(-2, -1))
    raise ValueError(f"Unknown view: {view!r}")


def invert_view(x: torch.Tensor, view: str) -> torch.Tensor:
    """Inverse of :func:`apply_view` (every supported view is an involution)."""
    return apply_view(x, view)
