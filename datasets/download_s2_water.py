"""Download and prepare Sentinel-2 Earth Surface Water dataset (giswqs/s2-water-dataset).

Converts 6-band Sentinel-2 uint16 GeoTIFFs (B2, B3, B4, B8, B11, B12) into true-color
RGB PNGs (B4=Red, B3=Green, B2=Blue) and binary water masks for TextGeoSeg training.
License: CC-BY-4.0.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Dict, List, Tuple

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from PIL import Image
import rasterio

WATER_QUERIES = [
    "Segment all rivers in this satellite image.",
    "Segment rivers, lakes, and water bodies.",
    "Highlight surface water and river channels.",
]


def _s2_rgb_uint8(tif_path: str | Path) -> np.ndarray:
    """Read bands [B4, B3, B2] (3, 2, 1) and apply clean 2-98% reflectance stretch."""
    with rasterio.open(tif_path) as src:
        # Band 1=B2(Blue), Band 2=B3(Green), Band 3=B4(Red) -> RGB order is [3, 2, 1]
        rgb = src.read([3, 2, 1]).astype(np.float32)  # (3, H, W)
    hwc = np.transpose(rgb, (1, 2, 0))
    # Per-image 2-98 percentile stretch preserves natural water/vegetation contrast
    valid = hwc[hwc > 0]
    if valid.size == 0:
        return np.zeros_like(hwc, dtype=np.uint8)
    lo, hi = np.percentile(hwc, (2.0, 98.0))
    if hi - lo < 1e-3:
        return np.zeros_like(hwc, dtype=np.uint8)
    scaled = np.clip((hwc - lo) / (hi - lo), 0.0, 1.0)
    # Mild gamma=0.85 brightens dark Sentinel-2 optical scenes closer to web imagery
    scaled = np.power(scaled, 0.85)
    return (scaled * 255.0).astype(np.uint8)


def _download_pair(
    scene_file: str,
    truth_file: str,
    split: str,
    out_root: Path,
    idx: int,
) -> Dict[str, str] | None:
    try:
        sc_local = hf_hub_download("giswqs/s2-water-dataset", scene_file, repo_type="dataset")
        tr_local = hf_hub_download("giswqs/s2-water-dataset", truth_file, repo_type="dataset")
    except Exception:
        return None

    rgb = _s2_rgb_uint8(sc_local)
    with rasterio.open(tr_local) as src:
        msk = (src.read(1) > 0).astype(np.uint8)

    fg_ratio = float(msk.mean())
    if fg_ratio < 0.002:
        return None

    stem = Path(scene_file).stem
    img_out = out_root / split / "images" / f"{stem}.png"
    msk_out = out_root / split / "masks" / f"{stem}.png"
    img_out.parent.mkdir(parents=True, exist_ok=True)
    msk_out.parent.mkdir(parents=True, exist_ok=True)

    Image.fromarray(rgb).save(img_out)
    Image.fromarray(msk * 255).save(msk_out)

    return {
        "image_path": str(img_out.resolve()),
        "mask_path": str(msk_out.resolve()),
        "query": WATER_QUERIES[idx % len(WATER_QUERIES)],
        "region_id": f"s2water_{stem}",
        "category": "water",
        "split": "train" if split == "train" else "val",
    }


def download_s2_water(
    out_dir: str | Path = "data/s2_water",
    manifest_out: str | Path = "data/s2_water_manifest.jsonl",
) -> Dict[str, int]:
    api = HfApi()
    files = set(api.list_repo_files("giswqs/s2-water-dataset", repo_type="dataset"))

    pairs: List[Tuple[str, str, str]] = []
    for sp, sc_dir, tr_dir in [
        ("train", "tra_scene", "tra_truth"),
        ("val", "val_scene", "val_truth"),
    ]:
        scenes = sorted(f for f in files if f.startswith(f"{sc_dir}/") and f.endswith(".tif"))
        for sc in scenes:
            stem = Path(sc).stem
            truth_stem = stem.replace("_6Bands_", "_")
            tr = f"{tr_dir}/{truth_stem}_Truth.tif"
            if tr in files:
                pairs.append((sc, tr, sp))

    out_root = Path(out_dir)
    records: List[Dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(_download_pair, sc, tr, sp, out_root, idx)
            for idx, (sc, tr, sp) in enumerate(pairs)
        ]
        for f in as_completed(futs):
            rec = f.result()
            if rec is not None:
                records.append(rec)

    man_path = Path(manifest_out)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    with man_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return {
        "total": len(records),
        "train": sum(1 for r in records if r["split"] == "train"),
        "val": sum(1 for r in records if r["split"] == "val"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Sentinel-2 Water dataset.")
    parser.add_argument("--out-dir", type=str, default="data/s2_water")
    parser.add_argument("--manifest-out", type=str, default="data/s2_water_manifest.jsonl")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = download_s2_water(args.out_dir, args.manifest_out)
    print("Downloaded S2-Water:", json.dumps(summary, indent=2))
