"""Shared forward helpers for test-time adaptation runners (no weight updates)."""

from __future__ import annotations

from typing import Any, Dict

import torch

from adaptation.view_voting import apply_view
from models.text_encoder import TextFeatures
from models.textgeoseg import TextGeoSeg


def apply_view_to_inputs(inputs: Dict[str, Any], view: str) -> Dict[str, Any]:
    """Apply a spatial view to every image-like tensor in a prepared batch dict."""
    if view == "identity":
        return inputs
    out = dict(inputs)
    for key in ("images", "sar", "rgb_01", "extra_bands"):
        if inputs.get(key) is not None:
            out[key] = apply_view(inputs[key], view)
    return out


def forward_probs(
    model: TextGeoSeg,
    inputs: Dict[str, Any],
    text_feats: TextFeatures,
    device: torch.device,
) -> torch.Tensor:
    """Forward one prepared batch with the given text features; returns (B,C,H,W) probs."""
    images = inputs["images"]
    sar = inputs["sar"]
    has_optical = inputs["has_optical"]
    use_gl = bool(getattr(model, "use_global_local", False))
    has_valid_opt = images is not None and (has_optical is None or bool((has_optical > 0).any()))
    global_ctx = None
    tile_coords = None
    if use_gl and has_valid_opt:
        global_ctx = model.encode_global_context(images)
        ref = images if images is not None else sar
        b = ref.shape[0]
        tile_coords = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=ref.dtype).expand(b, 4)
    out = model.forward_with_text_features(
        images,
        text_feats,
        rgb_01=inputs.get("rgb_01"),
        extra_bands=inputs.get("extra_bands"),
        band_mask=inputs.get("band_mask"),
        global_ctx=global_ctx,
        tile_coords=tile_coords,
        sar=sar,
        sar_band_mask=inputs.get("sar_band_mask"),
        has_optical=has_optical,
        has_sar=inputs["has_sar"],
    )
    return out.probs
