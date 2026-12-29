"""Controlled model & fusion ablation runner plus qualitative error visualization."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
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
from evaluation.metrics import compute_segmentation_metrics
from inference.visualization import create_mask_overlay
from models.textgeoseg import TextGeoSeg
from training.train import train_textgeoseg


def bootstrap_ci(values: List[float], n_boot: int = 500, seed: int = 42) -> Tuple[float, float, float]:
    """Compute mean and 95% bootstrap confidence interval."""
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(arr.mean())
    if len(arr) < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


@torch.no_grad()
def evaluate_checkpoint_with_ci(
    checkpoint_path: str,
    manifest_path: str,
    split: str = "val",
    max_samples: Optional[int] = None,
    visual_dir: Optional[Path] = None,
    num_visuals: int = 6,
) -> Dict[str, Any]:
    """Evaluate a trained checkpoint with 95% bootstrap CI and optional error-map visuals."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = TextGeoSeg.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tcfg = cfg.get("training", {})
    image_size = int(tcfg.get("image_size", 256))
    batch_size = int(tcfg.get("batch_size", 8))
    records = load_triplet_manifest(manifest_path)
    _, val_rec, test_rec = split_manifest_by_region(records, seed=int(cfg.get("seed", 42)))
    selected = val_rec if split == "val" else test_rec
    if max_samples is not None:
        selected = selected[:max_samples]

    ds_cls = (
        PairedSensorTripletDataset
        if bool(tcfg.get("paired_sensor", False))
        else (MultispectralTripletDataset if bool(tcfg.get("multispectral", False)) else GeoTextTripletDataset)
    )
    ds = ds_cls(selected, image_size=image_size, augmentor=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    per_sample: List[Dict[str, float]] = []
    timings_ms: List[float] = []
    saved_visuals = 0
    if visual_dir is not None:
        visual_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = 0
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        queries = list(batch["query"])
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

        t0 = time.perf_counter()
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
        timings_ms.append(((time.perf_counter() - t0) * 1000.0) / max(1, images.shape[0]))
        probs = out.probs.squeeze(1).cpu().numpy()
        gts = masks.squeeze(1).cpu().numpy()

        for i in range(probs.shape[0]):
            m = compute_segmentation_metrics(probs[i], gts[i], threshold=0.5)
            per_sample.append(m)

            if visual_dir is not None and saved_visuals < num_visuals and gts[i].max() > 0.5:
                save_error_panel(
                    rgb_01=(
                        (rgb_01[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        if rgb_01 is not None
                        else _unnormalize_imagenet(images[i])
                    ),
                    gt_mask=(gts[i] >= 0.5).astype(np.uint8),
                    pred_mask=(probs[i] >= 0.5).astype(np.uint8),
                    query=queries[i],
                    iou=m["iou"],
                    out_path=visual_dir / f"sample_{sample_idx:03d}.png",
                )
                saved_visuals += 1
            sample_idx += 1

    keys = ["iou", "miou", "dice", "precision", "recall", "pixel_accuracy", "boundary_f1", "boundary_iou"]
    metrics_mean = {k: float(np.mean([r[k] for r in per_sample])) for k in keys}
    iou_mean, iou_lo, iou_hi = bootstrap_ci([r["iou"] for r in per_sample])
    dice_mean, dice_lo, dice_hi = bootstrap_ci([r["dice"] for r in per_sample])
    bf1_mean, bf1_lo, bf1_hi = bootstrap_ci([r["boundary_f1"] for r in per_sample])
    proc = psutil.Process()

    return {
        "checkpoint": checkpoint_path,
        "split": split,
        "num_samples": len(per_sample),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "metrics": metrics_mean,
        "ci_95": {
            "iou": [iou_mean, iou_lo, iou_hi],
            "dice": [dice_mean, dice_lo, dice_hi],
            "boundary_f1": [bf1_mean, bf1_lo, bf1_hi],
        },
        "ms_per_image": float(np.mean(timings_ms)) if timings_ms else 0.0,
        "rss_memory_mb": float(proc.memory_info().rss / (1024.0 * 1024.0)),
    }


def _unnormalize_imagenet(tensor_chw: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    arr = tensor_chw.cpu().numpy() * std + mean
    return (np.clip(arr.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)


def save_error_panel(
    rgb_01: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    query: str,
    iou: float,
    out_path: Path,
) -> None:
    """Save 5-panel visual comparison: Image | GT | Prediction | Overlay | Error (TP/FP/FN)."""
    h, w = gt_mask.shape
    gt_vis = np.repeat((gt_mask * 255)[:, :, None], 3, axis=2).astype(np.uint8)
    pred_vis = np.repeat((pred_mask * 255)[:, :, None], 3, axis=2).astype(np.uint8)
    overlay = create_mask_overlay(rgb_01, pred_mask, color=(0, 220, 160), opacity=0.45, draw_contours=True)

    err = np.zeros((h, w, 3), dtype=np.uint8)
    tp = (gt_mask == 1) & (pred_mask == 1)
    fp = (gt_mask == 0) & (pred_mask == 1)
    fn = (gt_mask == 1) & (pred_mask == 0)
    err[tp] = (0, 210, 120)     # Green: TP
    err[fp] = (239, 68, 68)     # Red: FP
    err[fn] = (59, 130, 246)    # Blue: FN

    strip = np.concatenate([rgb_01, gt_vis, pred_vis, overlay, err], axis=1)
    banner = np.full((34, strip.shape[1], 3), 22, dtype=np.uint8)
    panel = np.concatenate([banner, strip], axis=0)
    title = f"Query: {query[:90]} | IoU={iou:.3f} | Green=TP Red=FP Blue=FN"
    cv2.putText(panel, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 242, 248), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))


def run_fusion_comparison(
    base_cfg_path: str,
    manifest_path: str,
    epochs: int = 2,
    max_train: int = 240,
    max_val: int = 151,
    output_dir: str = "checkpoints/fusion_ablation",
) -> List[Dict[str, Any]]:
    """Train & compare FiLM, Concatenation, Cross-Attention, and Hybrid fusion strategies."""
    base_cfg = yaml.safe_load(Path(base_cfg_path).read_text(encoding="utf-8"))
    results: List[Dict[str, Any]] = []
    for strat in ["film", "concat", "cross_attention", "hybrid"]:
        c = deepcopy(base_cfg)
        c["model"]["fusion"]["strategy"] = strat
        out_sub = str(Path(output_dir) / strat)
        train_res = train_textgeoseg(
            c,
            manifest_path=manifest_path,
            epochs_override=epochs,
            output_dir=out_sub,
            max_train_samples=max_train,
            max_val_samples=max_val,
        )
        best_pt = str(Path(out_sub) / "best.pt")
        eval_res = evaluate_checkpoint_with_ci(best_pt, manifest_path=manifest_path, split="val", max_samples=max_val)
        eval_res["strategy"] = strat
        eval_res["train_best_iou"] = float(train_res["best_iou"])
        results.append(eval_res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation comparison & error visuals.")
    parser.add_argument("--mode", type=str, default="compare", choices=["compare", "fusion"])
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--experiments", nargs="+", default=[], help="name=checkpoint_path pairs")
    parser.add_argument("--out-prefix", type=str, default="evaluation/reports/ablation_summary")
    parser.add_argument("--visual-dir", type=str, default=None)
    parser.add_argument("--base-config", type=str, default="configs/baseline_v4.yaml")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "fusion":
        rows = run_fusion_comparison(args.base_config, args.manifest, epochs=args.epochs)
    else:
        rows = []
        for spec in args.experiments:
            name, ckpt_path = spec.split("=", 1)
            vis = Path(args.visual_dir) / name if args.visual_dir else None
            res = evaluate_checkpoint_with_ci(
                ckpt_path,
                manifest_path=args.manifest,
                split=args.split,
                max_samples=args.max_samples,
                visual_dir=vis,
            )
            res["experiment"] = name
            rows.append(res)

    Path(f"{out_prefix}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    csv_path = Path(f"{out_prefix}.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "name", "params", "iou", "iou_ci95_lo", "iou_ci95_hi", "miou",
            "dice", "precision", "recall", "pixel_accuracy", "boundary_f1",
            "boundary_iou", "ms_per_image", "rss_memory_mb",
        ])
        for r in rows:
            m = r["metrics"]
            ci_iou = r["ci_95"]["iou"]
            writer.writerow([
                r.get("experiment", r.get("strategy", "exp")),
                r["num_parameters"],
                round(m["iou"], 6),
                round(ci_iou[1], 6),
                round(ci_iou[2], 6),
                round(m["miou"], 6),
                round(m["dice"], 6),
                round(m["precision"], 6),
                round(m["recall"], 6),
                round(m["pixel_accuracy"], 6),
                round(m["boundary_f1"], 6),
                round(m["boundary_iou"], 6),
                round(r["ms_per_image"], 3),
                round(r["rss_memory_mb"], 2),
            ])
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
