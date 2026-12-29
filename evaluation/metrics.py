"""Quantitative evaluation metrics for dense geospatial segmentation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel morphological boundary of a binary uint8 mask."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask, kernel, iterations=1)
    return (mask > 0).astype(np.uint8) - (eroded > 0).astype(np.uint8)


def compute_boundary_f1(
    pred_bin: np.ndarray, gt_bin: np.ndarray, tolerance_px: int = 2
) -> float:
    """Compute Boundary F1 score within a pixel tolerance radius."""
    pred_b = _extract_boundary(pred_bin.astype(np.uint8))
    gt_b = _extract_boundary(gt_bin.astype(np.uint8))

    pred_count = int(pred_b.sum())
    gt_count = int(gt_b.sum())
    if pred_count == 0 and gt_count == 0:
        return 1.0
    if pred_count == 0 or gt_count == 0:
        return 0.0

    ksize = 2 * tolerance_px + 1
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    pred_dil = cv2.dilate(pred_b, dilate_kernel)
    gt_dil = cv2.dilate(gt_b, dilate_kernel)

    precision = float((pred_b & gt_dil).sum()) / float(pred_count)
    recall = float((gt_b & pred_dil).sum()) / float(gt_count)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_boundary_iou(
    pred_bin: np.ndarray, gt_bin: np.ndarray, dilation_px: int = 2
) -> float:
    """Compute Boundary IoU within a morphological dilation band around object contours."""
    pred_b = _extract_boundary(pred_bin.astype(np.uint8))
    gt_b = _extract_boundary(gt_bin.astype(np.uint8))
    if int(pred_b.sum()) == 0 and int(gt_b.sum()) == 0:
        return 1.0
    if int(pred_b.sum()) == 0 or int(gt_b.sum()) == 0:
        return 0.0

    ksize = 2 * dilation_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    pred_band = cv2.dilate(pred_b, kernel) > 0
    gt_band = cv2.dilate(gt_b, kernel) > 0
    inter = float(np.logical_and(pred_band, gt_band).sum())
    union = float(np.logical_or(pred_band, gt_band).sum())
    return inter / max(1.0, union)


def compute_segmentation_metrics(
    pred_probs: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
    boundary_tolerance: int = 2,
) -> Dict[str, float]:
    """Compute mIoU, Foreground IoU, Dice, Precision, Recall, F1, Pixel Acc, Boundary F1 & Boundary IoU."""
    pred = (pred_probs >= threshold).astype(np.uint8)
    gt = (gt_mask >= 0.5).astype(np.uint8)

    tp = float(np.logical_and(pred == 1, gt == 1).sum())
    fp = float(np.logical_and(pred == 1, gt == 0).sum())
    fn = float(np.logical_and(pred == 0, gt == 1).sum())
    tn = float(np.logical_and(pred == 0, gt == 0).sum())

    eps = 1e-7
    fg_iou = (tp + eps) / (tp + fp + fn + eps) if (tp + fp + fn) > 0 else 1.0
    bg_iou = (tn + eps) / (tn + fp + fn + eps) if (tn + fp + fn) > 0 else 1.0
    miou = 0.5 * (fg_iou + bg_iou)
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps) if (2.0 * tp + fp + fn) > 0 else 1.0
    precision = (tp + eps) / (tp + fp + eps) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = (tp + eps) / (tp + fn + eps) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall) / (precision + recall + eps) if (precision + recall) > 0 else 0.0
    pixel_acc = (tp + tn) / max(1.0, tp + tn + fp + fn)
    boundary_f1 = compute_boundary_f1(pred, gt, tolerance_px=boundary_tolerance)
    boundary_iou = compute_boundary_iou(pred, gt, dilation_px=boundary_tolerance)

    return {
        "iou": float(fg_iou),
        "miou": float(miou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pixel_accuracy": float(pixel_acc),
        "boundary_f1": float(boundary_f1),
        "boundary_iou": float(boundary_iou),
    }


@dataclass
class MetricTracker:
    """Accumulates per-sample metrics and optional category/query slices."""

    records: List[Dict[str, float]] = field(default_factory=list)
    by_category: Dict[str, List[Dict[str, float]]] = field(default_factory=dict)

    def update(
        self,
        pred_probs: np.ndarray,
        gt_mask: np.ndarray,
        threshold: float = 0.5,
        category: str | None = None,
    ) -> Dict[str, float]:
        metrics = compute_segmentation_metrics(pred_probs, gt_mask, threshold=threshold)
        self.records.append(metrics)
        if category is not None:
            self.by_category.setdefault(category, []).append(metrics)
        return metrics

    @staticmethod
    def _average(items: List[Dict[str, float]]) -> Dict[str, float]:
        if not items:
            return {}
        keys = items[0].keys()
        return {k: float(np.mean([m[k] for m in items])) for k in keys}

    def summary(self) -> Dict[str, object]:
        out: Dict[str, object] = {"overall": self._average(self.records)}
        if self.by_category:
            out["by_category"] = {
                cat: self._average(vals) for cat, vals in sorted(self.by_category.items())
            }
        return out
