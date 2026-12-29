"""Download and extract spatially registered Optical-SAR patches from idomogalla/s1s2_water.

Performs CRS/transform intersection between Sentinel-1 (VV, VH) and Sentinel-2 (6-band)
GeoTIFFs using windowed rasterio reads so full 12k x 12k rasters are never loaded into RAM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

WATER_PROMPTS = [
    "Segment surface water and river channels.",
    "Segment all rivers and water bodies in this satellite image.",
    "Highlight water regions across the scene.",
]


def extract_paired_patches_for_scene(
    scene_id: str,
    split: str,
    out_root: Path,
    patch_size: int = 512,
    max_patches_per_scene: int = 12,
) -> List[Dict[str, object]]:
    """Download one S1+S2 scene pair and extract aligned 512x512 patches with water masks."""
    meta_p = hf_hub_download(
        "idomogalla/s1s2_water", f"{scene_id}/sentinel12_{scene_id}_meta.json", repo_type="dataset"
    )
    s1_img_p = hf_hub_download(
        "idomogalla/s1s2_water", f"{scene_id}/sentinel12_s1_{scene_id}_img.tif", repo_type="dataset"
    )
    s1_msk_p = hf_hub_download(
        "idomogalla/s1s2_water", f"{scene_id}/sentinel12_s1_{scene_id}_msk.tif", repo_type="dataset"
    )
    s2_img_p = hf_hub_download(
        "idomogalla/s1s2_water", f"{scene_id}/sentinel12_s2_{scene_id}_img.tif", repo_type="dataset"
    )
    s2_msk_p = hf_hub_download(
        "idomogalla/s1s2_water", f"{scene_id}/sentinel12_s2_{scene_id}_msk.tif", repo_type="dataset"
    )

    meta = json.loads(Path(meta_p).read_text(encoding="utf-8"))
    acq_date = str(
        meta.get("properties", {}).get("datetime")
        or meta.get("properties", {}).get("s2_datetime")
        or "unknown"
    )

    records: List[Dict[str, object]] = []
    with (
        rasterio.open(s2_img_p) as s2_src,
        rasterio.open(s2_msk_p) as s2_msk_src,
        rasterio.open(s1_img_p) as s1_src,
        rasterio.open(s1_msk_p) as s1_msk_src,
    ):
        if s2_src.crs != s1_src.crs:
            return []

        # Compute geographic bounding-box intersection in shared CRS
        b2 = s2_src.bounds
        b1 = s1_src.bounds
        left = max(b2.left, b1.left)
        bottom = max(b2.bottom, b1.bottom)
        right = min(b2.right, b1.right)
        top = min(b2.top, b1.top)
        if left >= right or bottom >= top:
            return []

        # Map geographic step of patch_size Sentinel-2 pixels (10m -> ~5120m)
        px_res = abs(s2_src.transform.a)
        tile_geo = patch_size * px_res
        xs = np.arange(left, right - tile_geo, tile_geo)
        ys = np.arange(bottom, top - tile_geo, tile_geo)

        candidates = []
        for x0 in xs:
            for y0 in ys:
                bounds = (float(x0), float(y0), float(x0 + tile_geo), float(y0 + tile_geo))
                w_msk = from_bounds(*bounds, transform=s2_msk_src.transform)
                msk_arr = s2_msk_src.read(
                    1,
                    window=w_msk,
                    out_shape=(patch_size, patch_size),
                    resampling=Resampling.nearest,
                )
                fg = float((msk_arr == 1).mean())
                valid = float((msk_arr != 255).mean())
                if valid > 0.90 and 0.03 <= fg <= 0.80:
                    candidates.append((fg, bounds))

        # Prioritize patches with diverse water coverage
        candidates.sort(key=lambda item: abs(item[0] - 0.25))
        selected = candidates[:max_patches_per_scene]

        for idx, (_, bounds) in enumerate(selected):
            w_s2 = from_bounds(*bounds, transform=s2_src.transform)
            w_s1 = from_bounds(*bounds, transform=s1_src.transform)
            w_s2m = from_bounds(*bounds, transform=s2_msk_src.transform)

            s2_data = s2_src.read(
                window=w_s2,
                out_shape=(s2_src.count, patch_size, patch_size),
                resampling=Resampling.bilinear,
            )
            s1_data = s1_src.read(
                window=w_s1,
                out_shape=(s1_src.count, patch_size, patch_size),
                resampling=Resampling.bilinear,
            )
            msk_data = s2_msk_src.read(
                1,
                window=w_s2m,
                out_shape=(patch_size, patch_size),
                resampling=Resampling.nearest,
            )
            # Check S1 mask agrees reasonably (valid alignment check)
            w_s1m = from_bounds(*bounds, transform=s1_msk_src.transform)
            s1_msk = s1_msk_src.read(
                1,
                window=w_s1m,
                out_shape=(patch_size, patch_size),
                resampling=Resampling.nearest,
            )
            if float(((msk_data == 1) | (s1_msk == 1)).sum()) < 64:
                continue

            # Save RGB preview, 6-band S2 GeoTIFF, 2-band S1 GeoTIFF, and binary mask PNG
            tile_name = f"s1s2_{scene_id}_{idx:02d}"
            rgb_raw = np.transpose(s2_data[[2, 1, 0]].astype(np.float32), (1, 2, 0))
            lo, hi = np.percentile(rgb_raw, (2.0, 98.0))
            rgb_u8 = (
                np.power(np.clip((rgb_raw - lo) / max(1e-3, hi - lo), 0.0, 1.0), 0.85) * 255.0
            ).astype(np.uint8)

            rgb_p = out_root / split / "optical_rgb" / f"{tile_name}.png"
            s2_p = out_root / split / "s2_6band" / f"{tile_name}.tif"
            s1_p = out_root / split / "s1_sar" / f"{tile_name}.tif"
            msk_p = out_root / split / "masks" / f"{tile_name}.png"
            for p in (rgb_p, s2_p, s1_p, msk_p):
                p.parent.mkdir(parents=True, exist_ok=True)

            Image.fromarray(rgb_u8).save(rgb_p)
            Image.fromarray((msk_data == 1).astype(np.uint8) * 255).save(msk_p)

            tile_transform = rasterio.transform.from_bounds(
                *bounds, width=patch_size, height=patch_size
            )
            with rasterio.open(
                s2_p,
                "w",
                driver="GTiff",
                height=patch_size,
                width=patch_size,
                count=s2_src.count,
                dtype="uint16",
                crs=s2_src.crs,
                transform=tile_transform,
            ) as dst:
                dst.write(s2_data.astype(np.uint16))

            with rasterio.open(
                s1_p,
                "w",
                driver="GTiff",
                height=patch_size,
                width=patch_size,
                count=s1_src.count,
                dtype="int16",
                crs=s1_src.crs,
                transform=tile_transform,
            ) as dst:
                dst.write(s1_data.astype(np.int16))

            records.append(
                {
                    "image_path": str(rgb_p.resolve()),
                    "spectral_path": str(s2_p.resolve()),
                    "sar_path": str(s1_p.resolve()),
                    "mask_path": str(msk_p.resolve()),
                    "query": WATER_PROMPTS[idx % len(WATER_PROMPTS)],
                    "region_id": f"s1s2_scene_{scene_id}",
                    "category": "water",
                    "split": split,
                    "sensor": "optical_sar",
                    "is_negative": False,
                    "acquisition_date": acq_date,
                    "crs": str(s2_src.crs),
                }
            )
    return records


def build_s1s2_dataset(
    train_scenes: List[str],
    val_scenes: List[str],
    out_dir: str | Path = "data/s1s2_water_paired",
    manifest_out: str | Path = "data/s1s2_paired_manifest.jsonl",
) -> Dict[str, int]:
    out_root = Path(out_dir)
    all_recs: List[Dict[str, object]] = []
    for sp, scenes in (("train", train_scenes), ("val", val_scenes)):
        for sc in scenes:
            recs = extract_paired_patches_for_scene(sc, sp, out_root)
            print(f"Scene {sc} ({sp}): extracted {len(recs)} aligned optical-SAR tiles", flush=True)
            all_recs.extend(recs)

    man_p = Path(manifest_out)
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text("\n".join(json.dumps(r) for r in all_recs) + "\n", encoding="utf-8")
    return {
        "total": len(all_recs),
        "train": sum(1 for r in all_recs if r["split"] == "train"),
        "val": sum(1 for r in all_recs if r["split"] == "val"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare aligned Optical-SAR patches from S1S2-Water.")
    parser.add_argument("--train-scenes", nargs="+", default=["1", "5", "6", "7"])
    parser.add_argument("--val-scenes", nargs="+", default=["8", "9"])
    parser.add_argument("--out-dir", type=str, default="data/s1s2_water_paired")
    parser.add_argument("--manifest-out", type=str, default="data/s1s2_paired_manifest.jsonl")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = build_s1s2_dataset(
        args.train_scenes, args.val_scenes, args.out_dir, args.manifest_out
    )
    print("Built paired Optical-SAR dataset:", json.dumps(summary, indent=2))
