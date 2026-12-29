"""Unit tests for Contribution B (Optical-SAR Sensor Adaptation) and Unified A+B+C model."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.paired_sensor_dataset import PairedSensorTripletDataset
from datasets.triplet_dataset import TripletRecord
from models.sensor_adaptation.sar_encoder import SAREncoder
from models.textgeoseg import TextGeoSeg
from training.losses import TextGeoSegLoss


def test_sar_encoder_1band_and_2band() -> None:
    enc = SAREncoder(out_dim=128, is_db=False)
    sar_2b = torch.randn(2, 2, 128, 128) * 150.0
    feats_2b, skips_2b = enc.forward_with_highres(sar_2b)
    assert [f.shape for f in feats_2b] == [
        (2, 128, 32, 32),
        (2, 128, 16, 16),
        (2, 128, 8, 8),
        (2, 128, 4, 4),
    ]
    assert skips_2b[0].shape == (2, 32, 128, 128)
    assert skips_2b[1].shape == (2, 64, 64, 64)

    sar_1b = torch.randn(1, 1, 128, 128) * 150.0
    feats_1b = enc(sar_1b)
    assert feats_1b[0].shape == (1, 128, 32, 32)


def test_unified_model_optical_sar_and_missing_modality() -> None:
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
        use_spatial_spectral=True,
        use_global_local=True,
        use_sensor_adaptation=True,
    )
    images = torch.randn(2, 3, 128, 128)
    rgb_01 = torch.rand(2, 3, 128, 128)
    extra = torch.rand(2, 3, 128, 128)
    band_mask = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    sar = torch.randn(2, 2, 128, 128) * 100.0
    sar_mask = torch.ones(2, 2)
    has_opt = torch.tensor([1.0, 0.0])  # sample 0 paired, sample 1 SAR-only
    has_sar = torch.tensor([1.0, 1.0])
    targets = (torch.rand(2, 1, 128, 128) > 0.5).float()

    out = model(
        images,
        queries=["Segment water bodies.", "Segment rivers."],
        rgb_01=rgb_01,
        extra_bands=extra,
        band_mask=band_mask,
        sar=sar,
        sar_band_mask=sar_mask,
        has_optical=has_opt,
        has_sar=has_sar,
    )
    assert out.logits.shape == (2, 1, 128, 128)
    assert out.opt_sensor_embedding is not None
    assert out.sar_sensor_embedding is not None
    assert out.modality_weights is not None
    alpha_opt, alpha_sar = out.modality_weights
    # Sample 1 has no optical -> alpha_opt must be ~0 and alpha_sar ~1
    assert float(alpha_opt[1].detach()) < 1e-3
    assert float(alpha_sar[1].detach()) > 0.999

    criterion = TextGeoSegLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        boundary_weight=1.0,
        spatial_weight=0.25,
        sensor_align_weight=0.25,
    )
    losses = criterion(
        out.logits,
        targets,
        pixel_embeddings=out.pixel_embeddings,
        text_embedding=out.text_embedding,
        spatial_attn_map=out.spatial_attn_map,
        sim_logits=out.sim_logits,
        opt_sensor_embedding=out.opt_sensor_embedding,
        sar_sensor_embedding=out.sar_sensor_embedding,
        pair_valid_mask=(has_opt > 0) & (has_sar > 0),
    )
    assert "sensor_align" in losses
    losses["loss"].backward()
    assert model.sar_encoder.s1_stem[0].weight.grad is not None
    assert model.sensor_fusion.gate_mlp[0].weight.grad is not None


def test_optical_only_model_rejects_sar_only_input() -> None:
    opt_only = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
        use_sensor_adaptation=False,
    )
    sar = torch.randn(1, 2, 64, 64)
    with pytest.raises(RuntimeError, match="sensor_adaptation is disabled"):
        opt_only(images=None, queries=["Segment water."], sar=sar)


def test_paired_sensor_dataset(tmp_path: Path) -> None:
    import rasterio

    img_p = tmp_path / "opt.png"
    msk_p = tmp_path / "msk.png"
    sar_p = tmp_path / "sar.tif"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img_p)
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(msk_p)
    with rasterio.open(
        sar_p, "w", driver="GTiff", height=64, width=64, count=2, dtype="int16"
    ) as dst:
        dst.write(np.random.randint(-200, 500, size=(2, 64, 64), dtype=np.int16))

    rec = TripletRecord(
        str(img_p), str(msk_p), "Segment surface water.", region_id="r1", sensor="optical_sar", sar_path=str(sar_p)
    )
    ds = PairedSensorTripletDataset([rec], image_size=64)
    item = ds[0]
    assert float(item["has_optical"]) == 1.0
    assert float(item["has_sar"]) == 1.0
    assert item["sar"].shape == (2, 64, 64)
