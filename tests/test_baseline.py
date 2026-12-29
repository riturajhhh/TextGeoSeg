"""Unit and integration tests for the TextGeoSeg baseline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.prepare_refsegrs import convert_refsegrs_folder
from datasets.triplet_dataset import (
    GeoTextTripletDataset,
    SyntheticGeoSmokeDataset,
    TripletRecord,
    load_triplet_manifest,
    split_manifest_by_region,
)
from evaluation.metrics import compute_segmentation_metrics
from inference.predict import predict_large_image
from inference.visualization import create_mask_overlay, mask_to_geojson
from models.image_encoder import ImageEncoder
from models.textgeoseg import TextGeoSeg
from preprocessing.image_loader import HAS_RASTERIO, load_satellite_image, save_geotiff_mask
from training.losses import TextGeoSegLoss


@pytest.mark.parametrize("backbone", ["resnet34", "convnext_tiny", "swin_t"])
def test_image_encoder_multiscale_shapes(backbone: str) -> None:
    enc = ImageEncoder(backbone=backbone, pretrained=False, out_dim=128)
    x = torch.randn(2, 3, 256, 256)
    feats = enc(x)
    assert len(feats) == 4
    expected_hw = [(64, 64), (32, 32), (16, 16), (8, 8)]
    for f, (eh, ew) in zip(feats, expected_hw):
        assert f.shape == (2, 128, eh, ew)


def test_image_encoder_multispectral_channels() -> None:
    enc = ImageEncoder(backbone="resnet34", pretrained=False, out_dim=64, in_channels=4)
    x = torch.randn(1, 4, 128, 128)
    feats = enc(x)
    assert feats[0].shape == (1, 64, 32, 32)


@pytest.mark.parametrize("strategy", ["film", "concat", "cross_attention", "hybrid"])
def test_textgeoseg_fusion_strategies_and_backward(strategy: str) -> None:
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        freeze_text_encoder=True,
        embed_dim=128,
        fusion_strategy=strategy,
        num_heads=4,
    )
    images = torch.randn(2, 3, 128, 128)
    targets = (torch.rand(2, 1, 128, 128) > 0.5).float()
    queries = [
        "Segment all rivers in this satellite image.",
        "Highlight buildings surrounded by vegetation.",
    ]

    out = model(images, queries=queries, return_attn=True)
    assert out.logits.shape == (2, 1, 128, 128)
    assert out.probs.shape == (2, 1, 128, 128)
    assert float(out.probs.detach().min()) >= 0.0 and float(out.probs.detach().max()) <= 1.0

    criterion = TextGeoSegLoss(
        bce_weight=1.0,
        dice_weight=1.0,
        focal_weight=0.5,
        boundary_weight=0.5,
        contrastive_weight=0.1,
    )
    losses = criterion(
        out.logits,
        targets,
        pixel_embeddings=out.pixel_embeddings,
        text_embedding=out.text_embedding,
    )
    assert "boundary" in losses
    losses["loss"].backward()

    # Verify gradients reach image encoder (incl. high-res skips), fusion, and decoder
    assert model.image_encoder.projections[0][0].weight.grad is not None
    assert model.image_encoder.detail_s1[0].weight.grad is not None
    assert model.decoder.mask_head.weight.grad is not None


def test_segmentation_metrics_exact() -> None:
    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[8:24, 8:24] = 1
    perfect = gt.astype(np.float32)
    m_perf = compute_segmentation_metrics(perfect, gt)
    assert m_perf["iou"] == pytest.approx(1.0, abs=1e-5)
    assert m_perf["dice"] == pytest.approx(1.0, abs=1e-5)
    assert m_perf["boundary_f1"] == pytest.approx(1.0, abs=1e-5)

    empty = np.zeros((32, 32), dtype=np.float32)
    m_empty = compute_segmentation_metrics(empty, gt)
    assert m_empty["iou"] < 1e-4
    assert m_empty["recall"] < 1e-4


def test_region_split_no_leakage() -> None:
    records = [
        TripletRecord(f"img_{i}.png", f"msk_{i}.png", "Segment buildings.", region_id=f"city_{i % 6}")
        for i in range(18)
    ]
    tr, va, te = split_manifest_by_region(records, seed=42)
    tr_r = {r.region_id for r in tr}
    va_r = {r.region_id for r in va}
    te_r = {r.region_id for r in te}
    assert tr_r.isdisjoint(va_r)
    assert tr_r.isdisjoint(te_r)
    assert va_r.isdisjoint(te_r)
    assert len(tr) + len(va) + len(te) == len(records)


def test_high_res_tiled_inference_and_overlay() -> None:
    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=False,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
    )
    large_img = np.random.randint(0, 255, size=(384, 512, 3), dtype=np.uint8)
    res = predict_large_image(
        model=model,
        image_rgb=large_img,
        query="Segment all rivers in this satellite image.",
        tile_size=256,
        overlap=64,
        batch_size=2,
        refine_mask=True,
    )
    assert res.prob_map.shape == (384, 512)
    assert res.binary_mask.shape == (384, 512)
    assert res.num_tiles == 6  # 2 vertical x 3 horizontal tiles

    overlay = create_mask_overlay(large_img, res.binary_mask)
    assert overlay.shape == (384, 512, 3)


def test_synthetic_smoke_dataset_sample() -> None:
    ds = SyntheticGeoSmokeDataset(num_samples=8, image_size=128, seed=7)
    sample = ds[0]
    assert sample["image"].shape == (3, 128, 128)
    assert sample["mask"].shape == (1, 128, 128)
    assert isinstance(sample["query"], str) and len(sample["query"]) > 5


def test_pretrained_resnet34_cached_and_geotiff_geojson(tmp_path: Path) -> None:
    assert HAS_RASTERIO, "rasterio should be installed"
    import rasterio
    from rasterio.transform import from_origin

    model = TextGeoSeg(
        backbone="resnet34",
        pretrained_image=True,
        text_model_name="sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only=True,
        embed_dim=128,
        fusion_strategy="hybrid",
        num_heads=4,
    )
    assert model.image_encoder.backbone_name == "resnet34"

    # Create a georeferenced GeoTIFF and verify CRS/transform preservation + GeoJSON export
    tif_path = tmp_path / "sample.tif"
    transform = from_origin(100.0, 50.0, 0.5, 0.5)
    img_arr = np.random.randint(0, 255, size=(3, 64, 64), dtype=np.uint8)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(img_arr)

    loaded = load_satellite_image(tif_path)
    assert loaded.is_georeferenced
    assert loaded.crs is not None
    assert loaded.transform == transform

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1
    out_tif = save_geotiff_mask(mask, tmp_path / "mask.tif", crs=loaded.crs, transform=loaded.transform)
    assert out_tif.exists()

    gj = mask_to_geojson(mask, query="Segment buildings.", transform=loaded.transform, crs=loaded.crs)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 1
    assert gj["features"][0]["properties"]["georeferenced"] is True


def test_refsegrs_converter_and_dataset_loader(tmp_path: Path) -> None:
    from PIL import Image

    ds_root = tmp_path / "RefSegRS"
    (ds_root / "images").mkdir(parents=True)
    (ds_root / "masks").mkdir(parents=True)

    for split_idx, (sp, stem) in enumerate([("train", "img_01"), ("val", "img_02"), ("test", "img_03")]):
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(ds_root / "images" / f"{stem}.png")
        Image.fromarray(np.full((64, 64), 255, dtype=np.uint8)).save(ds_root / "masks" / f"{stem}.png")
        (ds_root / f"output_phrase_{sp}.txt").write_text(
            f"{stem} buildings along the paved road {split_idx}\n",
            encoding="utf-8",
        )

    manifest = tmp_path / "manifest.jsonl"
    counts = convert_refsegrs_folder(ds_root, manifest)
    assert counts["total"] == 3
    assert counts["train"] == 1 and counts["val"] == 1 and counts["test"] == 1

    records = load_triplet_manifest(manifest)
    tr, va, te = split_manifest_by_region(records)
    assert len(tr) == 1 and len(va) == 1 and len(te) == 1

    ds = GeoTextTripletDataset(tr, image_size=64)
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["mask"].shape == (1, 64, 64)
    assert "buildings along the paved road" in item["query"]
