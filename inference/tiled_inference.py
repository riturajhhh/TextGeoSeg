"""Contribution C: Configurable multi-scale global-local tiled inference engine."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from adaptation.prompt_bank import (
    REGISTER_TEMPLATES,
    encode_prompt_bank,
    ensemble_text_features,
)
from inference.mask_refinement import refine_segmentation_mask
from models.global_context.overlap_consistency import confidence_weighted_tile_window
from models.text_encoder import TextFeatures
from models.textgeoseg import TextGeoSeg
from preprocessing.image_loader import image_to_tensor


@dataclass
class TiledInferenceResult:
    """Structured tiled inference output including overlap seam consistency metric."""

    query: str
    prob_map: np.ndarray
    binary_mask: np.ndarray
    confidence_score: float
    segmented_area_ratio: float
    segmented_pixels: int
    inference_time_ms: float
    num_tiles: int
    tile_size: int
    overlap: int
    overlap_disagreement: float


def _tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = max(1, tile_size - overlap)
    starts = list(range(0, max(1, length - tile_size + 1), stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


@torch.no_grad()
def run_global_local_tiled_inference(
    model: TextGeoSeg,
    image_rgb: np.ndarray,
    query: str,
    device: Optional[torch.device] = None,
    tile_size: int = 256,
    overlap: int = 64,
    batch_size: int = 4,
    threshold: float = 0.5,
    refine_mask: bool = True,
    use_confidence_weighting: bool = True,
    global_context_weight: float = 1.0,
    use_prompt_ensemble: bool = False,
    use_flip_tta: bool = False,
) -> TiledInferenceResult:
    """Run global-scene + local-tile segmentation with overlap consistency tracking."""
    t0 = time.perf_counter()
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    orig_h, orig_w = image_rgb.shape[:2]
    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    padded = (
        np.pad(image_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        if (pad_h > 0 or pad_w > 0)
        else image_rgb
    )
    h, w = padded.shape[:2]
    ys = _tile_starts(h, tile_size, overlap)
    xs = _tile_starts(w, tile_size, overlap)
    coords: List[Tuple[int, int]] = [(y, x) for y in ys for x in xs]

    if use_prompt_ensemble:
        base_text_feats = ensemble_text_features(
            encode_prompt_bank(model, [query], device=device, templates=REGISTER_TEMPLATES)
        )
    else:
        base_text_feats = model.encode_text([query], device=device)

    # Encode full scene once if model supports feature-space global context
    global_ctx = None
    if hasattr(model, "encode_global_context") and getattr(model, "use_global_local", False):
        g_tensor = image_to_tensor(image_rgb, size=(256, 256)).unsqueeze(0).to(device)
        global_ctx = model.encode_global_context(g_tensor)

    prob_acc = np.zeros((h, w), dtype=np.float32)
    prob_sq_acc = np.zeros((h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    count_acc = np.zeros((h, w), dtype=np.float32)
    base_win = confidence_weighted_tile_window(tile_size, edge_suppression_power=1.5)

    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        tiles = torch.stack(
            [image_to_tensor(padded[y : y + tile_size, x : x + tile_size]) for (y, x) in batch_coords],
            dim=0,
        ).to(device)
        cur_b = tiles.shape[0]
        tile_boxes = torch.tensor(
            [
                [y / max(1, h), x / max(1, w), (y + tile_size) / max(1, h), (x + tile_size) / max(1, w)]
                for (y, x) in batch_coords
            ],
            dtype=torch.float32,
            device=device,
        )
        tiled_text = TextFeatures(
            token_embeddings=base_text_feats.token_embeddings.expand(cur_b, -1, -1),
            attention_mask=base_text_feats.attention_mask.expand(cur_b, -1),
            sentence_embedding=base_text_feats.sentence_embedding.expand(cur_b, -1),
        )
        if getattr(model, "use_global_local", False):
            out = model.forward_with_text_features(
                tiles,
                tiled_text,
                global_ctx=global_ctx,
                tile_coords=tile_boxes,
                global_context_weight=global_context_weight,
            )
            probs_t = out.probs.squeeze(1)
            if use_flip_tta:
                p_h = model.forward_with_text_features(
                    torch.flip(tiles, dims=[-1]),
                    tiled_text,
                    global_ctx=global_ctx,
                    tile_coords=tile_boxes,
                    global_context_weight=global_context_weight,
                ).probs.squeeze(1)
                p_v = model.forward_with_text_features(
                    torch.flip(tiles, dims=[-2]),
                    tiled_text,
                    global_ctx=global_ctx,
                    tile_coords=tile_boxes,
                    global_context_weight=global_context_weight,
                ).probs.squeeze(1)
                probs_t = (probs_t + torch.flip(p_h, dims=[-1]) + torch.flip(p_v, dims=[-2])) / 3.0
        else:
            out = model.forward_with_text_features(tiles, tiled_text)
            probs_t = out.probs.squeeze(1)
            if use_flip_tta:
                p_h = model.forward_with_text_features(torch.flip(tiles, dims=[-1]), tiled_text).probs.squeeze(1)
                p_v = model.forward_with_text_features(torch.flip(tiles, dims=[-2]), tiled_text).probs.squeeze(1)
                probs_t = (probs_t + torch.flip(p_h, dims=[-1]) + torch.flip(p_v, dims=[-2])) / 3.0

        tile_probs = probs_t.cpu().numpy()
        for idx, (y, x) in enumerate(batch_coords):
            tp = tile_probs[idx]
            if use_confidence_weighting:
                # Emphasize decisive predictions (away from 0.5 uncertainty) inside overlap
                conf_w = 0.5 + np.abs(tp - 0.5)
                w_map = base_win * conf_w
            else:
                w_map = base_win
            prob_acc[y : y + tile_size, x : x + tile_size] += tp * w_map
            prob_sq_acc[y : y + tile_size, x : x + tile_size] += (tp * tp) * w_map
            weight_acc[y : y + tile_size, x : x + tile_size] += w_map
            count_acc[y : y + tile_size, x : x + tile_size] += 1.0

    merged = prob_acc / np.maximum(weight_acc, 1e-6)
    mean_sq = prob_sq_acc / np.maximum(weight_acc, 1e-6)
    overlap_mask = count_acc[:orig_h, :orig_w] > 1.5
    if overlap_mask.any():
        var_map = np.maximum(0.0, mean_sq[:orig_h, :orig_w] - merged[:orig_h, :orig_w] ** 2)
        overlap_disagreement = float(np.sqrt(var_map[overlap_mask]).mean())
    else:
        overlap_disagreement = 0.0

    prob_map = merged[:orig_h, :orig_w].astype(np.float32)
    binary_mask = (
        refine_segmentation_mask(prob_map, image_rgb, threshold=threshold)
        if refine_mask
        else (prob_map >= threshold).astype(np.uint8)
    )
    fg_pixels = int(binary_mask.sum())
    total_pixels = max(1, orig_h * orig_w)
    conf = (
        float(prob_map[binary_mask == 1].mean())
        if fg_pixels > 0
        else float(1.0 - prob_map.mean())
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TiledInferenceResult(
        query=query,
        prob_map=prob_map,
        binary_mask=binary_mask,
        confidence_score=conf,
        segmented_area_ratio=float(fg_pixels / total_pixels),
        segmented_pixels=fg_pixels,
        inference_time_ms=elapsed_ms,
        num_tiles=len(coords),
        tile_size=tile_size,
        overlap=overlap,
        overlap_disagreement=overlap_disagreement,
    )
