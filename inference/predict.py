"""Scalable overlapping-tile inference for high-resolution satellite imagery."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from adaptation.prompt_bank import (
    REGISTER_TEMPLATES,
    encode_prompt_bank,
    ensemble_text_features,
)
from inference.mask_refinement import refine_segmentation_mask
from models.textgeoseg import TextGeoSeg
from preprocessing.image_loader import image_to_tensor


@dataclass
class PredictionResult:
    """Output of text-guided segmentation inference on an image."""

    query: str
    prob_map: np.ndarray  # H x W float32 in [0, 1]
    binary_mask: np.ndarray  # H x W uint8 in {0, 1}
    confidence_score: float
    segmented_area_ratio: float
    segmented_pixels: int
    inference_time_ms: float
    num_tiles: int


def _cosine_blend_window(tile_size: int) -> np.ndarray:
    """Create a 2D cosine/Hann window with non-zero floor to avoid zero-weight edges."""
    if tile_size <= 1:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    win_1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    win_1d = np.clip(win_1d, 0.1, 1.0)
    return np.outer(win_1d, win_1d).astype(np.float32)


def _compute_tile_coords(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    coords = list(range(0, max(1, length - tile_size + 1), stride))
    if coords[-1] + tile_size < length:
        coords.append(length - tile_size)
    return coords


@torch.no_grad()
def predict_large_image(
    model: TextGeoSeg,
    image_rgb: np.ndarray,
    query: str,
    device: Optional[torch.device] = None,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 4,
    threshold: float = 0.5,
    refine_mask: bool = True,
    global_context_weight: float = 0.15,
    use_prompt_ensemble: bool = False,
    use_flip_tta: bool = False,
) -> PredictionResult:
    """Segment a high-resolution satellite image using overlapping tile batching + global context."""
    t0 = time.perf_counter()
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    orig_h, orig_w = image_rgb.shape[:2]
    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(
            image_rgb,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="reflect",
        )
    else:
        padded = image_rgb

    h, w = padded.shape[:2]
    ys = _compute_tile_coords(h, tile_size, overlap)
    xs = _compute_tile_coords(w, tile_size, overlap)
    coords: List[Tuple[int, int]] = [(y, x) for y in ys for x in xs]

    prob_acc = np.zeros((h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    blend_win = _cosine_blend_window(tile_size)

    # Encode natural-language query once (optionally via canonical prompt bank)
    if use_prompt_ensemble:
        base_text_feats = ensemble_text_features(
            encode_prompt_bank(model, [query], device=device, templates=REGISTER_TEMPLATES)
        )
    else:
        base_text_feats = model.encode_text([query], device=device)

    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        tiles = torch.stack(
            [
                image_to_tensor(padded[y : y + tile_size, x : x + tile_size])
                for (y, x) in batch_coords
            ],
            dim=0,
        ).to(device)

        cur_b = tiles.shape[0]
        from models.text_encoder import TextFeatures

        tiled_text = TextFeatures(
            token_embeddings=base_text_feats.token_embeddings.expand(cur_b, -1, -1),
            attention_mask=base_text_feats.attention_mask.expand(cur_b, -1),
            sentence_embedding=base_text_feats.sentence_embedding.expand(cur_b, -1),
        )
        out = model.forward_with_text_features(tiles, tiled_text)
        tile_probs_t = out.probs.squeeze(1)
        if use_flip_tta:
            p_h = model.forward_with_text_features(torch.flip(tiles, dims=[-1]), tiled_text).probs.squeeze(1)
            p_v = model.forward_with_text_features(torch.flip(tiles, dims=[-2]), tiled_text).probs.squeeze(1)
            tile_probs_t = (tile_probs_t + torch.flip(p_h, dims=[-1]) + torch.flip(p_v, dims=[-2])) / 3.0
        tile_probs = tile_probs_t.cpu().numpy()

        for idx, (y, x) in enumerate(batch_coords):
            prob_acc[y : y + tile_size, x : x + tile_size] += tile_probs[idx] * blend_win
            weight_acc[y : y + tile_size, x : x + tile_size] += blend_win

    merged = prob_acc / np.maximum(weight_acc, 1e-6)
    prob_map = merged[:orig_h, :orig_w].astype(np.float32)

    # Fuse scene-wide global context pass when image is larger than a single tile
    if global_context_weight > 0.0 and (orig_h > tile_size or orig_w > tile_size):
        global_tensor = image_to_tensor(
            image_rgb, size=(tile_size, tile_size)
        ).unsqueeze(0).to(device)
        global_out = model.forward_with_text_features(global_tensor, base_text_feats)
        global_prob = global_out.probs.squeeze(0).squeeze(0).cpu().numpy()
        global_up = cv2.resize(
            global_prob.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )
        prob_map = (
            (1.0 - global_context_weight) * prob_map + global_context_weight * global_up
        ).astype(np.float32)

    if refine_mask:
        binary_mask = refine_segmentation_mask(
            prob_map, image_rgb, threshold=threshold
        )
    else:
        binary_mask = (prob_map >= threshold).astype(np.uint8)

    fg_pixels = int(binary_mask.sum())
    total_pixels = max(1, orig_h * orig_w)
    conf = (
        float(prob_map[binary_mask == 1].mean())
        if fg_pixels > 0
        else float(1.0 - prob_map.mean())
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PredictionResult(
        query=query,
        prob_map=prob_map,
        binary_mask=binary_mask,
        confidence_score=conf,
        segmented_area_ratio=float(fg_pixels / total_pixels),
        segmented_pixels=fg_pixels,
        inference_time_ms=elapsed_ms,
        num_tiles=len(coords),
    )
