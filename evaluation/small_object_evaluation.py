"""Small-object (<5% area), medium/large object, and thin-road segmentation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.paired_sensor_dataset import PairedSensorTripletDataset
from datasets.triplet_dataset import (
    GeoTextTripletDataset,
    load_triplet_manifest,
    split_manifest_by_region,
)
from evaluation.metrics import MetricTracker
from models.textgeoseg import TextGeoSeg


@torch.no_grad()
def evaluate_object_scales(
    model: TextGeoSeg,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Slice performance into small (<5% area), medium (5-25%), large (>25%), and thin roads."""
    model.eval()
    by_size = MetricTracker()
    by_structure = MetricTracker()

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        queries = list(batch["query"])
        categories = list(batch.get("category", ["unknown"] * len(queries)))
        rgb_01 = batch["rgb_01"].to(device) if "rgb_01" in batch else None
        extra_bands = batch["extra_bands"].to(device) if "extra_bands" in batch else None
        band_mask = batch["band_mask"].to(device) if "band_mask" in batch else None
        sar = batch["sar"].to(device) if "sar" in batch else None
        sar_band_mask = batch["sar_band_mask"].to(device) if "sar_band_mask" in batch else None
        has_optical = batch["has_optical"].to(device) if "has_optical" in batch else None
        has_sar = batch["has_sar"].to(device) if "has_sar" in batch else None

        use_gl = bool(getattr(model, "use_global_local", False))
        has_valid_opt = has_optical is None or bool((has_optical > 0).any())
        global_ctx = model.encode_global_context(images) if (use_gl and has_valid_opt) else None
        tile_coords = (
            torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=images.dtype).expand(
                images.shape[0], 4
            )
            if (use_gl and has_valid_opt)
            else None
        )

        out = model(
            images,
            queries=queries,
            rgb_01=rgb_01,
            extra_bands=extra_bands,
            band_mask=band_mask,
            global_ctx=global_ctx,
            tile_coords=tile_coords,
            sar=sar,
            sar_band_mask=sar_band_mask,
            has_optical=has_optical,
            has_sar=has_sar,
        )
        probs = out.probs.squeeze(1).cpu().numpy()
        gts = masks.squeeze(1).cpu().numpy()

        for i in range(probs.shape[0]):
            fg_ratio = float((gts[i] >= 0.5).mean())
            if fg_ratio == 0.0:
                bucket = "negative_empty"
            elif fg_ratio < 0.05:
                bucket = "small_lt_5pct"
            elif fg_ratio < 0.25:
                bucket = "medium_5_25pct"
            else:
                bucket = "large_gt_25pct"
            by_size.update(probs[i], gts[i], threshold=threshold, category=bucket)

            q_low = f"{queries[i]} {categories[i]}".lower()
            if "road" in q_low or "highway" in q_low or "street" in q_low:
                by_structure.update(probs[i], gts[i], threshold=threshold, category="thin_roads")
            elif "river" in q_low or "water" in q_low:
                by_structure.update(probs[i], gts[i], threshold=threshold, category="water_rivers")
            elif "building" in q_low or "house" in q_low or "car" in q_low:
                by_structure.update(probs[i], gts[i], threshold=threshold, category="urban_objects")

    return {
        "overall": by_size.summary().get("overall", {}),
        "by_size_bucket": by_size.summary().get("by_category", {}),
        "by_structure_type": by_structure.summary().get("by_category", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Small-object and thin-structure evaluation.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = TextGeoSeg.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    tcfg = cfg.get("training", {})
    records = load_triplet_manifest(args.manifest)
    _, val_rec, test_rec = split_manifest_by_region(records, seed=int(cfg.get("seed", 42)))
    selected = val_rec if args.split == "val" else test_rec
    if args.max_samples is not None:
        selected = selected[: args.max_samples]

    ds_cls = (
        PairedSensorTripletDataset
        if bool(tcfg.get("paired_sensor", False))
        else (MultispectralTripletDataset if bool(tcfg.get("multispectral", False)) else GeoTextTripletDataset)
    )
    ds = ds_cls(selected, image_size=int(tcfg.get("image_size", 256)), augmentor=None)
    loader = DataLoader(ds, batch_size=int(tcfg.get("batch_size", 8)), shuffle=False, num_workers=0)
    res = evaluate_object_scales(model, loader, device=device)
    res["checkpoint"] = args.checkpoint
    res["split"] = args.split
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
