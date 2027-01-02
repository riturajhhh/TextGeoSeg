"""Tests for boundary-guided decoder, edge contour loss, prompt augmentation, and inference options."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from adaptation.prompt_bank import canonical_core
from inference.mask_refinement import refine_segmentation_mask
from inference.predict import predict_large_image
from models.textgeoseg import TextGeoSeg
from preprocessing.prompt_augmentation import QueryPromptAugmentor
from training.losses import TextGeoSegLoss


def test_boundary_head_and_mlp_text_encoder_forward_backward():
    cfg = yaml.safe_load(open("configs/colab_edge_prompt.yaml", encoding="utf-8"))
    cfg["model"]["image_encoder"]["pretrained"] = False
    cfg["model"]["text_encoder"]["local_files_only"] = True

    model = TextGeoSeg.from_config(cfg)
    assert model.use_boundary_head is True
    assert model.decoder.use_boundary_head is True
    assert any(p.requires_grad for p in model.text_encoder.encoder.parameters())

    x = torch.randn(2, 3, 128, 128)
    y = torch.zeros(2, 1, 128, 128)
    y[:, :, 24:96, 32:88] = 1.0

    out = model(x, queries=["segment buildings", "trace paved streets"])
    assert out.logits.shape == (2, 1, 128, 128)
    assert out.edge_logits is not None
    assert out.edge_logits.shape == (2, 1, 128, 128)

    criterion = TextGeoSegLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=1.5,
        edge_weight=1.5,
        cldice_weight=0.5,
    )
    loss_dict = criterion(
        out.logits,
        y,
        pixel_embeddings=out.pixel_embeddings,
        text_embedding=out.text_embedding,
        spatial_attn_map=out.spatial_attn_map,
        sim_logits=out.sim_logits,
        edge_logits=out.edge_logits,
    )
    assert "edge" in loss_dict
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()


def test_query_prompt_augmentor_and_canonical_core():
    aug = QueryPromptAugmentor(prob=1.0, seed=123)
    seen = {aug("Segment roads.", "road") for _ in range(25)}
    assert len(seen) >= 8

    assert canonical_core("Can you show me all buildings in this satellite image?") == "buildings"
    assert canonical_core("Where are agricultural fields located in this image?") == "agricultural fields"
    assert canonical_core("Please mark paved highways with sharp edges.") == "paved highways"


def test_refine_mask_snaps_and_preserves_thin_roads():
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[16:48, 16:48] = 220
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[16:48, 16:48] = 0.85
    # Single-pixel pinhole inside foreground
    prob[30, 30] = 0.2
    # Thin diagonal road ridge
    for i in range(6, 58):
        prob[i, 58 - i] = 0.8
        rgb[i, 58 - i] = 190

    mask = refine_segmentation_mask(prob, rgb, threshold=0.5, preserve_thin_structures=True)
    assert mask[30, 30] == 1
    assert mask[10, 48] == 1


@pytest.mark.parametrize("use_flip_tta", [False, True])
def test_predict_large_image_prompt_ensemble_and_tta(use_flip_tta: bool):
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_local_files_only=True,
        embed_dim=128,
        num_heads=4,
        use_boundary_head=True,
    )
    img = np.random.default_rng(7).integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    pred = predict_large_image(
        model,
        img,
        "Can you show me the buildings in this satellite image?",
        device=torch.device("cpu"),
        tile_size=64,
        overlap=16,
        use_prompt_ensemble=True,
        use_flip_tta=use_flip_tta,
    )
    assert pred.prob_map.shape == (128, 128)
    assert pred.binary_mask.shape == (128, 128)
