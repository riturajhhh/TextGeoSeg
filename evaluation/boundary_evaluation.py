"""Boundary quality evaluation (Boundary F1, Boundary IoU, thin-structure precision/recall)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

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
from evaluation.metrics import compute_boundary_f1, compute_boundary_iou
from models.textgeoseg import TextGeoSeg


@torch.no_grad()
def evaluate_boundaries(
    model: TextGeoSeg,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    tolerances: List[int] | None = None,
) -> Dict[str, Any]:
    """Compute multi-tolerance Boundary F1 & Boundary IoU plus thin-road/river slices."""
    tolerances = tolerances or [1, 2, 4]
    model.eval()
    all_bf1: Dict[int, List[float]] = {t: [] for t in tolerances}
    all_biou: Dict[int, List[float]] = {t: [] for t in tolerances}
    thin_bf1: List[float] = []
    thin_biou: List[float] = []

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
            pred_bin = probs[i] >= threshold
            gt_bin = gts[i] >= 0.5
            for tol in tolerances:
                all_bf1[tol].append(compute_boundary_f1(pred_bin, gt_bin, tolerance_px=tol))
                all_biou[tol].append(compute_boundary_iou(pred_bin, gt_bin, dilation_px=tol))
            q_low = f"{queries[i]} {categories[i]}".lower()
            if any(k in q_low for k in ("road", "river", "stream", "waterway")):
                thin_bf1.append(compute_boundary_f1(pred_bin, gt_bin, tolerance_px=2))
                thin_biou.append(compute_boundary_iou(pred_bin, gt_bin, dilation_px=2))

    return {
        "num_samples": len(all_bf1[tolerances[0]]),
        "boundary_f1_by_tolerance": {f"{t}px": float(np.mean(v)) for t, v in all_bf1.items() if v},
        "boundary_iou_by_tolerance": {f"{t}px": float(np.mean(v)) for t, v in all_biou.items() if v},
        "thin_structures": {
            "count": len(thin_bf1),
            "boundary_f1_2px": float(np.mean(thin_bf1)) if thin_bf1 else 0.0,
            "boundary_iou_2px": float(np.mean(thin_biou)) if thin_biou else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TextGeoSeg boundary quality.")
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
    image_size = int(tcfg.get("image_size", 256))
    batch_size = int(tcfg.get("batch_size", 8))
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
    ds = ds_cls(selected, image_size=image_size, augmentor=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    res = evaluate_boundaries(model, loader, device=device)
    res["checkpoint"] = args.checkpoint
    res["split"] = args.split
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
