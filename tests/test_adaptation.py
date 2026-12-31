"""Unit tests for the label-free test-time adaptation utilities (default-off)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from adaptation.forward_utils import apply_view_to_inputs, forward_probs
from adaptation.gate_adapter import (
    GATE_OBJECTIVES,
    flip_consistency,
    install_gate_adapter,
    optimise_gate_on_batch,
)
from adaptation.prompt_bank import (
    REGISTER_TEMPLATES,
    TEMPLATE_SETS,
    build_prompt_bank,
    canonical_core,
    encode_prompt_bank,
    ensemble_text_features,
)
from adaptation.test_time_prompt import TPTConfig, adapt_prompt_on_batch, encode_with_soft_prompt, _init_soft_prompt
from adaptation.view_voting import apply_view, available_views, invert_view
from models.textgeoseg import TextGeoSeg


def _tiny_model(use_sensor: bool = False) -> TextGeoSeg:
    return TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        freeze_image_backbone=True,
        freeze_text_encoder=True,
        text_max_length=24,
        embed_dim=32,
        fusion_strategy="hybrid",
        num_heads=2,
        dropout=0.0,
        num_classes=1,
        use_spatial_spectral=False,
        use_global_local=False,
        use_sensor_adaptation=use_sensor,
        sar_is_db=False,
    ).eval()


def _paired_inputs(batch: int = 2, size: int = 128) -> dict:
    return {
        "images": torch.randn(batch, 3, size, size),
        "rgb_01": torch.rand(batch, 3, size, size),
        "extra_bands": torch.randn(batch, 3, size, size),
        "band_mask": torch.ones(batch, 3),
        "sar": torch.randn(batch, 2, size, size),
        "sar_band_mask": torch.ones(batch, 2),
        "has_optical": torch.ones(batch),
        "has_sar": torch.ones(batch),
    }


def test_canonical_core_and_prompt_bank():
    assert canonical_core("paved road") == "paved road"
    assert canonical_core("the paved road") == "paved road"
    assert canonical_core("Segment the paved road in this satellite image.") == "paved road"
    assert (
        canonical_core("Please identify and outline the van in the parking area visible in the satellite image.")
        == "van in the parking area"
    )
    assert canonical_core("Highlight all rivers and water bodies in this satellite image.") == "rivers and water bodies"
    bank = build_prompt_bank(["paved road"], REGISTER_TEMPLATES)[0]
    assert bank[0] == "paved road"
    assert len(bank) == len(REGISTER_TEMPLATES)
    assert "canonical" in TEMPLATE_SETS


def test_view_involution_and_available_views():
    x = torch.randn(2, 3, 8, 8)
    for view in available_views("flips"):
        assert torch.equal(invert_view(apply_view(x, view), view), x)
    assert available_views("none") == ("identity",)


def test_ensemble_text_features_shapes():
    torch.manual_seed(0)
    model = _tiny_model(use_sensor=False)
    feats = encode_prompt_bank(model, ["paved road", "river"], device=torch.device("cpu"))
    merged = ensemble_text_features(feats)
    assert merged.token_embeddings.shape[0] == 2
    assert merged.token_embeddings.shape[2] == model.embed_dim
    assert merged.token_embeddings.shape[1] == merged.attention_mask.shape[1]
    norms = merged.sentence_embedding.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_gate_adapter_optimises_only_scalars():
    torch.manual_seed(0)
    model = _tiny_model(use_sensor=True)
    inputs = _paired_inputs()
    device = torch.device("cpu")
    with torch.no_grad():
        text = model.encode_text(["paved road", "paved road"], device=device)
    base = model.sensor_fusion
    with install_gate_adapter(model) as adapter:
        assert adapter is not None and model.sensor_fusion is adapter
        losses = optimise_gate_on_batch(
            model, adapter, lambda: forward_probs(model, inputs, text, device), steps=2, lr=0.05
        )
        assert len(losses) == 2 and all(torch.isfinite(torch.tensor(v)) for v in losses)
        assert torch.isfinite(adapter.bias).all()
        # the trained gate MLP is shared, not copied
        assert adapter.gate_mlp is base.gate_mlp
    assert model.sensor_fusion is base


def test_gate_consistency_objective_optimises_only_scalars():
    torch.manual_seed(0)
    model = _tiny_model(use_sensor=True)
    inputs = _paired_inputs()
    device = torch.device("cpu")
    with torch.no_grad():
        text = model.encode_text(["paved road", "paved road"], device=device)
    base = model.sensor_fusion
    with torch.no_grad():
        p_a = torch.rand(2, 1, 8, 8)
        p_b = torch.rand(2, 1, 8, 8)
    assert float(flip_consistency(p_a, p_a)) == 0.0
    assert float(flip_consistency(p_a, p_b)) > 0.0
    assert "consistency" in GATE_OBJECTIVES

    with install_gate_adapter(model) as adapter:
        assert adapter is not None
        with pytest.raises(ValueError):
            optimise_gate_on_batch(
                model, adapter, lambda: forward_probs(model, inputs, text, device),
                steps=1, lr=0.05, objective="consistency", view_forward_fn=None,
            )

        def view_fn() -> torch.Tensor:
            p = forward_probs(model, apply_view_to_inputs(inputs, "hflip"), text, device)
            return invert_view(p, "hflip")

        losses = optimise_gate_on_batch(
            model,
            adapter,
            lambda: forward_probs(model, inputs, text, device),
            steps=2,
            lr=0.05,
            objective="consistency",
            view_forward_fn=view_fn,
        )
        assert len(losses) == 2 and all(torch.isfinite(torch.tensor(v)) for v in losses)
        assert losses[1] < losses[0]
        assert torch.isfinite(adapter.bias).all() and torch.isfinite(adapter.log_scale)
        assert adapter.gate_mlp is base.gate_mlp
    assert model.sensor_fusion is base


def test_tpt_only_prompt_receives_gradients():
    torch.manual_seed(0)
    model = _tiny_model(use_sensor=False)
    device = torch.device("cpu")
    cfg = TPTConfig(prompt_len=4, steps=1, lr=0.01)
    soft = _init_soft_prompt(model.text_encoder, cfg).to(device).requires_grad_(True)
    feats = encode_with_soft_prompt(model.text_encoder, ["paved road", "river"], soft, device)
    assert feats.token_embeddings.requires_grad
    loss = feats.sentence_embedding.sum()
    loss.backward()
    assert soft.grad is not None and torch.isfinite(soft.grad).all()
    assert int(soft.numel()) == 4 * model.text_encoder.encoder.config.hidden_size

    inputs = _paired_inputs(batch=2, size=128)
    adapted, info = adapt_prompt_on_batch(model, inputs, ["paved road", "river"], device, cfg)
    assert info["trainable_params"] == int(soft.numel())
    assert info["text_encoder_trainable_params_after"] == 0
    assert adapted.sentence_embedding.shape == (2, model.embed_dim)


def test_additive_prompt_is_baseline_equivalent_at_init_and_trains():
    torch.manual_seed(0)
    model = _tiny_model(use_sensor=False)
    device = torch.device("cpu")
    cfg = TPTConfig(prompt_len=4, steps=1, lr=0.01, param_mode="additive")
    queries = ["paved road", "river"]
    with torch.no_grad():
        base = model.encode_text(queries, device=device)
    soft = _init_soft_prompt(model.text_encoder, cfg).to(device)
    assert torch.count_nonzero(soft) == 0
    feats = encode_with_soft_prompt(model.text_encoder, queries, soft, device, param_mode="additive")
    assert torch.allclose(feats.sentence_embedding, base.sentence_embedding, atol=1e-5)
    assert torch.allclose(feats.token_embeddings, base.token_embeddings, atol=1e-5)
    soft.requires_grad_(True)
    feats = encode_with_soft_prompt(model.text_encoder, queries, soft, device, param_mode="additive")
    feats.sentence_embedding.sum().backward()
    assert soft.grad is not None and soft.grad.abs().sum() > 0

    inputs = _paired_inputs(batch=2, size=128)
    adapted, info = adapt_prompt_on_batch(model, inputs, queries, device, cfg)
    assert info["tpt_param_mode"] == "additive"
    assert info["trainable_params"] == int(soft.numel())
    assert info["text_encoder_trainable_params_after"] == 0
    assert info["tpt_losses"] == info["tpt_losses"] and len(info["tpt_losses"]) == 1
