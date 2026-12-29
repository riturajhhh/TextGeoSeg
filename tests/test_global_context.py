"""Unit tests for Contribution C (Global-Local Context Preservation & Overlap Consistency)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.tiled_inference import run_global_local_tiled_inference
from models.global_context.overlap_consistency import OverlapConsistencyLoss
from models.textgeoseg import TextGeoSeg


def test_global_local_model_forward_backward_and_tiled_inference() -> None:
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
        use_global_local=True,
        global_grid_size=8,
    )
    local_tiles = torch.randn(2, 3, 128, 128)
    global_img = torch.randn(2, 3, 128, 128)
    coords = torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]])

    g_ctx = model.encode_global_context(global_img)
    assert g_ctx is not None and g_ctx.context_tokens.shape == (2, 64, 128)

    out = model(
        local_tiles,
        queries=["Segment all roads.", "Segment all rivers."],
        global_ctx=g_ctx,
        tile_coords=coords,
    )
    assert out.logits.shape == (2, 1, 128, 128)
    out.logits.mean().backward()
    assert model.global_local_fusion.cross_attn.in_proj_weight.grad is not None
    assert model.local_tile_enhancer.coord_mlp[0].weight.grad is not None

    # Test tiled inference engine with overlap disagreement calculation
    large_rgb = np.random.randint(0, 255, size=(384, 512, 3), dtype=np.uint8)
    res = run_global_local_tiled_inference(
        model=model,
        image_rgb=large_rgb,
        query="Segment all roads.",
        tile_size=256,
        overlap=64,
        batch_size=2,
        refine_mask=True,
    )
    assert res.prob_map.shape == (384, 512)
    assert res.num_tiles == 6
    assert res.overlap_disagreement >= 0.0


def test_overlap_consistency_loss() -> None:
    loss_fn = OverlapConsistencyLoss()
    p1 = torch.rand(2, 1, 32, 32, requires_grad=True)
    p2 = p1.detach().clone()
    assert float(loss_fn(p1, p2).detach()) == 0.0
    p3 = torch.rand(2, 1, 32, 32)
    loss = loss_fn(p1, p3)
    loss.backward()
    assert p1.grad is not None
