"""Phase 4 & Phase 6 quantitative benchmark and fusion ablation runner."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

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
    SyntheticGeoSmokeDataset,
    load_triplet_manifest,
    split_manifest_by_region,
)
from evaluation.metrics import MetricTracker
from models.textgeoseg import TextGeoSeg
from training.train import train_textgeoseg


@torch.no_grad()
def evaluate_sliced_benchmark(
    model: TextGeoSeg,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate overall metrics plus slices by query length, object size, and category."""
    model.eval()
    overall = MetricTracker()
    by_query_len = MetricTracker()
    by_obj_size = MetricTracker()
    timings_ms: List[float] = []

    total_batches = len(dataloader)
    log_every = max(1, total_batches // 10)
    processed = 0

    for b_idx, batch in enumerate(dataloader, start=1):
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
        has_valid_opt = (
            images is not None and (has_optical is None or bool((has_optical > 0).any()))
        )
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        timings_ms.append(elapsed_ms / max(1, images.shape[0]))

        probs_np = out.probs.squeeze(1).cpu().numpy()
        masks_np = masks.squeeze(1).cpu().numpy()

        for i in range(probs_np.shape[0]):
            p = probs_np[i]
            g = masks_np[i]
            q = queries[i]
            cat = str(categories[i])

            overall.update(p, g, threshold=threshold, category=cat)

            q_bucket = "short_query" if len(q.split()) <= 5 else "long_query"
            by_query_len.update(p, g, threshold=threshold, category=q_bucket)

            fg_ratio = float((g >= 0.5).mean())
            if fg_ratio < 0.05:
                size_bucket = "small_object"
            elif fg_ratio < 0.20:
                size_bucket = "medium_object"
            else:
                size_bucket = "large_object"
            by_obj_size.update(p, g, threshold=threshold, category=size_bucket)

        processed += probs_np.shape[0]
        if b_idx % log_every == 0 or b_idx == total_batches:
            print(
                f"Evaluated [{b_idx}/{total_batches}] ({processed} samples) "
                f"avg_infer={float(np.mean(timings_ms)):.1f} ms/img",
                flush=True,
            )

    proc = psutil.Process(os.getpid())
    return {
        "num_samples": processed,
        "overall": overall.summary(),
        "by_query_length": by_query_len.summary().get("by_category", {}),
        "by_object_size": by_obj_size.summary().get("by_category", {}),
        "mean_inference_ms_per_image": float(np.mean(timings_ms)) if timings_ms else 0.0,
        "rss_memory_mb": round(proc.memory_info().rss / (1024.0 * 1024.0), 2),
    }


def save_report_csv(report: Dict[str, Any], csv_path: Path, label: str = "eval") -> None:
    """Flatten overall and sliced benchmark metrics into a CSV table."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    overall_all = report.get("overall", {}).get("overall", {})
    if overall_all:
        rows.append({"run": label, "slice": "overall", **overall_all})
    for cat, vals in sorted(report.get("overall", {}).get("by_category", {}).items()):
        rows.append({"run": label, "slice": f"category:{cat}", **vals})
    for qlen, vals in sorted(report.get("by_query_length", {}).items()):
        rows.append({"run": label, "slice": f"query:{qlen}", **vals})
    for osize, vals in sorted(report.get("by_object_size", {}).items()):
        rows.append({"run": label, "slice": f"size:{osize}", **vals})

    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_fusion_ablation(
    base_cfg: Dict[str, Any],
    strategies: List[str],
    manifest_path: Optional[str] = None,
    smoke_test: bool = False,
    epochs: int = 2,
    output_dir: str = "checkpoints/ablations",
) -> List[Dict[str, Any]]:
    """Train and compare multiple fusion strategies under identical hyperparameters."""
    results: List[Dict[str, Any]] = []
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_size = int(base_cfg.get("training", {}).get("image_size", 256))
    batch_size = int(base_cfg.get("training", {}).get("batch_size", 4))
    seed = int(base_cfg.get("seed", 42))

    if smoke_test or manifest_path is None:
        eval_ds = SyntheticGeoSmokeDataset(num_samples=12, image_size=image_size, seed=seed + 2000)
    else:
        records = load_triplet_manifest(manifest_path)
        _, _, test_rec = split_manifest_by_region(records, seed=seed)
        eval_ds = GeoTextTripletDataset(test_rec, image_size=image_size, augmentor=None)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    for strat in strategies:
        cfg = deepcopy(base_cfg)
        cfg["model"]["fusion"]["strategy"] = strat
        strat_dir = out_root / strat
        train_textgeoseg(
            cfg,
            manifest_path=manifest_path,
            smoke_test=smoke_test,
            epochs_override=epochs,
            output_dir=str(strat_dir),
        )
        ckpt = torch.load(strat_dir / "best.pt", map_location=device, weights_only=False)
        model = TextGeoSeg.from_config(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        eval_res = evaluate_sliced_benchmark(model, eval_loader, device=device)
        overall_metrics = eval_res["overall"].get("overall", {})
        results.append(
            {
                "strategy": strat,
                "is_smoke_test": bool(smoke_test or manifest_path is None),
                "metrics": overall_metrics,
                "by_query_length": eval_res["by_query_length"],
                "by_object_size": eval_res["by_object_size"],
                "mean_inference_ms_per_image": eval_res["mean_inference_ms_per_image"],
            }
        )

    (out_root / "ablation_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TextGeoSeg evaluation or fusion ablation benchmark.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Evaluate a trained checkpoint on val/test split.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--report-prefix", type=str, default=None, help="Optional path prefix for saving .json and .csv reports.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["concat", "film", "cross_attention", "hybrid"],
    )
    parser.add_argument("--output-dir", type=str, default="checkpoints/ablations")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.checkpoint:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        eval_cfg = ckpt.get("config", cfg)
        model = TextGeoSeg.from_config(eval_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        image_size = int(eval_cfg.get("training", {}).get("image_size", 256))
        batch_size = int(eval_cfg.get("training", {}).get("batch_size", 8))
        seed = int(eval_cfg.get("seed", 42))
        if args.manifest:
            records = load_triplet_manifest(args.manifest)
            _, val_rec, test_rec = split_manifest_by_region(records, seed=seed)
            selected_rec = val_rec if args.split == "val" else test_rec
            if args.max_test_samples is not None:
                selected_rec = selected_rec[: args.max_test_samples]
            use_ms = bool(eval_cfg.get("training", {}).get("multispectral", False))
            use_paired = bool(eval_cfg.get("training", {}).get("paired_sensor", False))
            ds_cls = (
                PairedSensorTripletDataset
                if use_paired
                else (MultispectralTripletDataset if use_ms else GeoTextTripletDataset)
            )
            eval_ds = ds_cls(selected_rec, image_size=image_size, augmentor=None)
        else:
            eval_ds = SyntheticGeoSmokeDataset(num_samples=16, image_size=image_size, seed=seed + 2000)

        eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        res = evaluate_sliced_benchmark(model, eval_loader, device=device)
        res["image_size"] = image_size
        res["split"] = args.split
        res["checkpoint"] = args.checkpoint
        if args.report_prefix:
            json_path = Path(f"{args.report_prefix}.json")
            csv_path = Path(f"{args.report_prefix}.csv")
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            save_report_csv(res, csv_path, label=Path(args.report_prefix).name)
        else:
            out_name = "refsegrs_full_test_eval.json" if args.max_test_samples is None else "test_eval.json"
            out_path = Path(args.checkpoint).parent / out_name
            out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    else:
        summary = run_fusion_ablation(
            cfg,
            strategies=args.strategies,
            manifest_path=args.manifest,
            smoke_test=args.smoke_test,
            epochs=args.epochs,
            output_dir=args.output_dir,
        )
        print(json.dumps(summary, indent=2))
