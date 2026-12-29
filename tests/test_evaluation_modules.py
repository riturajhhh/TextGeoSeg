"""Unit tests for evaluation modules and qualitative visualization panels."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.triplet_dataset import SyntheticGeoSmokeDataset
from evaluation.ablation import bootstrap_ci, save_error_panel
from evaluation.boundary_evaluation import evaluate_boundaries
from evaluation.small_object_evaluation import evaluate_object_scales
from inference.mask_refinement import refine_segmentation_mask
from models.textgeoseg import TextGeoSeg
from training.losses import SoftClDiceLoss


def test_bootstrap_ci_bounds() -> None:
    mean_v, lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8], n_boot=200, seed=42)
    assert abs(mean_v - 0.5) < 1e-6
    assert 0.2 <= lo <= mean_v <= hi <= 0.8


def test_boundary_and_small_object_evaluation(tmp_path: Path) -> None:
    ds = SyntheticGeoSmokeDataset(num_samples=4, image_size=64, seed=7)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        embed_dim=64,
        fusion_strategy="hybrid",
        num_heads=4,
    )
    device = torch.device("cpu")
    bnd = evaluate_boundaries(model, loader, device=device, tolerances=[1, 2])
    assert bnd["num_samples"] == 4
    assert "1px" in bnd["boundary_f1_by_tolerance"]
    assert "2px" in bnd["boundary_iou_by_tolerance"]

    scale = evaluate_object_scales(model, loader, device=device)
    assert "overall" in scale
    assert "by_size_bucket" in scale

    out_png = tmp_path / "error_panel.png"
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[10:25, 10:25] = 1
    pred = np.zeros((64, 64), dtype=np.uint8)
    pred[12:28, 12:28] = 1
    save_error_panel(rgb, gt, pred, "Segment water", 0.55, out_png)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_soft_cldice_and_thin_road_refinement() -> None:
    loss_fn = SoftClDiceLoss(iters=3)
    target = torch.zeros((2, 1, 64, 64))
    target[:, :, 31:33, 4:60] = 1.0  # 2px thin road
    logits_good = torch.full((2, 1, 64, 64), -5.0)
    logits_good[:, :, 31:33, 4:60] = 5.0
    logits_broken = logits_good.clone()
    logits_broken[:, :, :, 24:36] = -5.0  # 12px topology break
    assert loss_fn(logits_good, target) < loss_fn(logits_broken, target)

    # Ensure thin 2px line in dark shadow stays preserved by mask refinement
    img = np.full((64, 64, 3), 80, dtype=np.uint8)
    prob = np.full((64, 64), 0.1, dtype=np.float32)
    prob[31:33, 10:54] = 0.56
    refined = refine_segmentation_mask(prob, img, threshold=0.5, preserve_thin_structures=True)
    assert int(refined[31:33, 15:50].sum()) > 50
