"""Edge-snapping and thin-structure-preserving mask refinement."""

from __future__ import annotations

import cv2
import numpy as np


def _guided_filter_gray(
    guide_gray: np.ndarray, src: np.ndarray, radius: int = 2, eps: float = 2e-3
) -> np.ndarray:
    """Fast local linear guided filter aligning probability transitions to image edges."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide_gray, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(guide_gray * src, cv2.CV_32F, ksize)
    cov_ip = corr_ip - mean_i * mean_p

    corr_ii = cv2.boxFilter(guide_gray * guide_gray, cv2.CV_32F, ksize)
    var_i = corr_ii - mean_i * mean_i

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return mean_a * guide_gray + mean_b


def refine_segmentation_mask(
    prob_map: np.ndarray,
    image_rgb: np.ndarray,
    threshold: float = 0.5,
    min_region_area: int = 12,
    guided_radius: int = 2,
    guided_eps: float = 1e-3,
    preserve_thin_structures: bool = True,
    fill_small_holes_area: int = 20,
) -> np.ndarray:
    """Refine predicted probability map by snapping boundaries to RGB edges without diluting thin roads.

    1. Applies a sharp RGB-guided linear filter (`guided_eps=1e-3`) to snap object
       contours tightly onto visual luminance boundaries in the satellite image.
    2. Computes morphological white top-hat (`prob - opening`) to protect narrow 1-4px
       linear roads/streams from box-filter attenuation.
    3. Removes small isolated speckle components while preserving thin elongated filaments,
       and optionally fills tiny interior pinholes.
    """
    prob_f = np.clip(prob_map.astype(np.float32), 0.0, 1.0)
    if image_rgb.shape[:2] == prob_f.shape[:2]:
        guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        prob_aligned = _guided_filter_gray(
            guide, prob_f, radius=guided_radius, eps=guided_eps
        )
        prob_blended = np.clip(0.70 * prob_aligned + 0.30 * prob_f, 0.0, 1.0)
    else:
        prob_blended = prob_f

    if preserve_thin_structures:
        kernel_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(prob_f, cv2.MORPH_OPEN, kernel_thin)
        thin_ridge = np.clip(prob_f - opened, 0.0, 1.0)
        # Never let guided-filter smoothing push narrow high-confidence ridges below threshold
        prob_refined = np.where(
            thin_ridge >= 0.12, np.maximum(prob_f, prob_blended), prob_blended
        )
    else:
        prob_refined = prob_blended

    binary = (prob_refined >= threshold).astype(np.uint8)

    if min_region_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        cleaned = np.zeros_like(binary)
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            span = max(bw, bh)
            aspect = span / max(1.0, float(min(bw, bh)))
            if area >= min_region_area or (preserve_thin_structures and area >= 8 and span >= 7 and aspect >= 2.8):
                cleaned[labels == label_idx] = 1
        binary = cleaned

    if fill_small_holes_area > 0:
        inv = (1 - binary).astype(np.uint8)
        n_inv, lbl_inv, st_inv, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        h_img, w_img = binary.shape
        for lid in range(1, n_inv):
            area = int(st_inv[lid, cv2.CC_STAT_AREA])
            x0 = int(st_inv[lid, cv2.CC_STAT_LEFT])
            y0 = int(st_inv[lid, cv2.CC_STAT_TOP])
            bw = int(st_inv[lid, cv2.CC_STAT_WIDTH])
            bh = int(st_inv[lid, cv2.CC_STAT_HEIGHT])
            touches_border = x0 == 0 or y0 == 0 or (x0 + bw) >= w_img or (y0 + bh) >= h_img
            if not touches_border and area <= fill_small_holes_area:
                binary[lbl_inv == lid] = 1

    return binary
