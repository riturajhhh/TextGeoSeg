"""Tiled inference benchmark comparing tile sizes, overlap disagreement (seams), latency, and RSS memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image
import psutil
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.triplet_dataset import load_triplet_manifest, split_manifest_by_region
from evaluation.metrics import compute_segmentation_metrics
from inference.tiled_inference import run_global_local_tiled_inference
from models.textgeoseg import TextGeoSeg
from preprocessing.image_loader import load_satellite_image


def benchmark_tiled_configs(
    checkpoint_path: str,
    manifest_path: str,
    tile_sizes: List[int] | None = None,
    overlap: int = 64,
    max_scenes: int = 12,
    split: str = "val",
) -> Dict[str, Any]:
    """Evaluate tiled inference accuracy, seam disagreement, latency, and peak RSS across tile sizes."""
    tile_sizes = tile_sizes or [256, 512]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = TextGeoSeg.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    records = load_triplet_manifest(manifest_path)
    _, val_rec, test_rec = split_manifest_by_region(records, seed=int(cfg.get("seed", 42)))
    selected = [
        r for r in (val_rec if split == "val" else test_rec)
        if r.mask_path and "loveda" in str(r.image_path).lower()
    ][:max_scenes]
    if not selected:
        selected = [r for r in (val_rec if split == "val" else test_rec) if r.mask_path][:max_scenes]

    proc = psutil.Process()
    report: Dict[str, Any] = {
        "checkpoint": checkpoint_path,
        "num_scenes": len(selected),
        "overlap": overlap,
        "tile_configs": {},
    }

    for ts in tile_sizes:
        ious: List[float] = []
        bf1s: List[float] = []
        disagreements: List[float] = []
        latencies_ms: List[float] = []
        tile_counts: List[int] = []

        for rec in selected:
            loaded = load_satellite_image(rec.image_path)
            if rec.mask_path is None:
                gt = np.zeros((loaded.height, loaded.width), dtype=np.float32)
            else:
                with Image.open(rec.mask_path) as m_img:
                    m_arr = (np.array(m_img.convert("L"), dtype=np.uint8) > 0).astype(np.float32)
                if m_arr.shape != (loaded.height, loaded.width):
                    m_arr = cv2.resize(
                        m_arr,
                        (loaded.width, loaded.height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                gt = m_arr
            res = run_global_local_tiled_inference(
                model=model,
                image_rgb=loaded.image,
                query=rec.query,
                device=device,
                tile_size=ts,
                overlap=overlap,
                batch_size=4,
                refine_mask=True,
                use_confidence_weighting=True,
            )
            m = compute_segmentation_metrics(res.prob_map, gt, threshold=0.5)
            ious.append(m["iou"])
            bf1s.append(m["boundary_f1"])
            disagreements.append(res.overlap_disagreement)
            latencies_ms.append(res.inference_time_ms)
            tile_counts.append(res.num_tiles)

        report["tile_configs"][f"tile_{ts}"] = {
            "tile_size": ts,
            "mean_iou": float(np.mean(ious)) if ious else 0.0,
            "mean_boundary_f1": float(np.mean(bf1s)) if bf1s else 0.0,
            "mean_overlap_disagreement": float(np.mean(disagreements)) if disagreements else 0.0,
            "mean_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
            "mean_num_tiles": float(np.mean(tile_counts)) if tile_counts else 0.0,
            "rss_memory_mb": float(proc.memory_info().rss / (1024.0 * 1024.0)),
        }

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tiled inference configurations.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--tile-sizes", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--max-scenes", type=int, default=12)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    res = benchmark_tiled_configs(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        tile_sizes=args.tile_sizes,
        overlap=args.overlap,
        max_scenes=args.max_scenes,
        split=args.split,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
