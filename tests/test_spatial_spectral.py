"""Unit and integration tests for Contribution A (Spatial-Spectral) & Dataset Validator."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.dataset_validator import validate_manifest
from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.triplet_dataset import TripletRecord
from models.spatial_spectral.spectral_adapter import SpectralInputAdapter
from models.textgeoseg import TextGeoSeg
from training.losses import TextGeoSegLoss


def test_spectral_adapter_mixed_batch_zero_fabrication() -> None:
    adapter = SpectralInputAdapter(num_extra_bands=3, out_dim=64, use_spectral_indices=True)
    rgb = torch.rand(2, 3, 64, 64)
    extra = torch.rand(2, 3, 64, 64)
    # Sample 0 is RGB-only (band_mask=0); Sample 1 has real NIR/SWIR (band_mask=1)
    band_mask = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    feats = adapter(rgb, extra_bands=extra, band_mask=band_mask)
    assert feats is not None and len(feats) == 3
    for f in feats:
        # Sample 0 must be strictly zero so RGB-only samples never fabricate spectral features
        assert float(f[0].detach().abs().max()) == 0.0
        assert float(f[1].detach().abs().max()) > 0.0

    # Pure RGB batch returns None cleanly
    assert adapter(rgb, extra_bands=None) is None
    assert adapter(rgb, extra_bands=extra, band_mask=torch.zeros(2, 3)) is None


def test_spatial_spectral_model_forward_backward_and_mixed_rgb_ms() -> None:
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
        use_spatial_spectral=True,
        use_spectral_adapter=True,
        num_extra_bands=3,
    )
    images = torch.randn(2, 3, 128, 128)
    rgb_01 = torch.rand(2, 3, 128, 128)
    extra = torch.rand(2, 3, 128, 128)
    band_mask = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    targets = (torch.rand(2, 1, 128, 128) > 0.5).float()
    queries = [
        "Segment residential buildings near trees.",
        "Segment rivers and surface water bodies.",
    ]

    out = model(
        images,
        queries=queries,
        rgb_01=rgb_01,
        extra_bands=extra,
        band_mask=band_mask,
    )
    assert out.logits.shape == (2, 1, 128, 128)
    assert out.spatial_attn_map is not None and out.spatial_attn_map.shape == (2, 1, 16, 16)
    assert out.sim_logits is not None and out.sim_logits.shape == (2, 1, 32, 32)

    criterion = TextGeoSegLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        focal_weight=0.5,
        boundary_weight=1.0,
        contrastive_weight=0.1,
        spatial_weight=0.25,
    )
    losses = criterion(
        out.logits,
        targets,
        pixel_embeddings=out.pixel_embeddings,
        text_embedding=out.text_embedding,
        spatial_attn_map=out.spatial_attn_map,
        sim_logits=out.sim_logits,
    )
    assert "spatial" in losses
    losses["loss"].backward()
    assert model.spatial_spectral_branch.p3_token_attn.spatial_gate[0].weight.grad is not None
    assert model.spatial_spectral_branch.spectral_adapter.stem_s4[0].weight.grad is not None


def test_v4_checkpoint_backward_compatible_and_transferable() -> None:
    ckpt_path = ROOT_DIR / "checkpoints" / "archive_v4_baseline" / "best.pt"
    if not ckpt_path.exists():
        pytest.skip("v4 archive checkpoint not present")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    v4_model = TextGeoSeg.from_config(ckpt["config"])
    v4_model.load_state_dict(ckpt["model_state_dict"], strict=True)

    # Also verify non-strict transfer into Contribution A model has zero unexpected keys
    ss_model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
        use_spatial_spectral=True,
    )
    missing, unexpected = ss_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    assert len(unexpected) == 0
    assert all(
        k.startswith(("spatial_spectral_branch.", "alignment_head.")) for k in missing
    )


def test_multispectral_dataset_and_manifest_validator(tmp_path: Path) -> None:
    import rasterio

    img_rgb = tmp_path / "rgb.png"
    msk_rgb = tmp_path / "msk.png"
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(img_rgb)
    Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(msk_rgb)

    s2_tif = tmp_path / "s2.tif"
    arr_6b = np.random.randint(100, 3000, size=(6, 64, 64), dtype=np.uint16)
    with rasterio.open(
        s2_tif, "w", driver="GTiff", height=64, width=64, count=6, dtype="uint16"
    ) as dst:
        dst.write(arr_6b)

    rec_rgb = TripletRecord(str(img_rgb), str(msk_rgb), "Segment roads.", region_id="r1", split="train")
    rec_s2 = TripletRecord(
        str(img_rgb),
        str(msk_rgb),
        "Segment rivers.",
        region_id="r2",
        split="val",
        sensor="sentinel2_6band",
        spectral_path=str(s2_tif),
    )
    ds = MultispectralTripletDataset([rec_rgb, rec_s2], image_size=64)
    item0 = ds[0]
    item1 = ds[1]
    assert item0["band_mask"].tolist() == [0.0, 0.0, 0.0]
    assert item1["band_mask"].tolist() == [1.0, 1.0, 1.0]
    assert item1["extra_bands"].shape == (3, 64, 64)

    man = tmp_path / "manifest.jsonl"
    man.write_text(
        json.dumps({"image_path": str(img_rgb), "mask_path": str(msk_rgb), "query": "Segment roads.", "region_id": "r1", "split": "train"}) + "\n"
        + json.dumps({"image_path": str(s2_tif), "mask_path": str(msk_rgb), "query": "Segment rivers.", "region_id": "r2", "split": "val", "sensor": "sentinel2_6band"}) + "\n",
        encoding="utf-8",
    )
    rep = validate_manifest(man, check_rasters=True)
    assert rep.is_valid
    assert rep.total_records == 2
