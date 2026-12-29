"""Download a balanced high-res subset of LoveDA from HuggingFace (chloechia/loveda).

Uses HTTPS URLs directly into clean local directories (avoiding Windows colon
issues on 'urban:rural train images') and prioritizes water/river, forest,
agriculture, building, and road classes for multi-domain TextGeoSeg training.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import quote

import numpy as np
from PIL import Image
import requests

BASE_URL = "https://huggingface.co/datasets/chloechia/loveda/resolve/main"

CLASS_META: Dict[int, Dict[str, object]] = {
    2: {
        "name": "building",
        "templates": [
            "Segment all buildings in this satellite image.",
            "Identify buildings and urban structures.",
        ],
    },
    3: {
        "name": "road",
        "templates": [
            "Segment roads in this satellite image.",
            "Highlight road networks and paved pathways.",
        ],
    },
    4: {
        "name": "water",
        "templates": [
            "Segment all rivers in this satellite image.",
            "Highlight rivers, lakes, and water bodies.",
        ],
    },
    6: {
        "name": "forest",
        "templates": [
            "Segment forest regions and tree canopy.",
            "Highlight dense vegetation and forest land.",
        ],
    },
    7: {
        "name": "agriculture",
        "templates": [
            "Segment agricultural fields and cropland.",
            "Identify cultivated farmland regions.",
        ],
    },
}


def _fetch_bytes(url: str, timeout: int = 25) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def _process_candidate(
    split: str, idx: int, out_root: Path, min_fg_pixels: int = 1024
) -> Tuple[int, str, np.ndarray, Path] | None:
    mask_folder = f"urban:rural {split} masks"
    mask_url = f"{BASE_URL}/{quote(mask_folder)}/{idx}.png"
    try:
        m_bytes = _fetch_bytes(mask_url)
    except Exception:
        return None
    mask_arr = np.array(Image.open(io.BytesIO(m_bytes)), dtype=np.uint8)
    present = set(np.unique(mask_arr).tolist())
    # Must contain at least one target class above min_fg_pixels
    has_target = any(
        int((mask_arr == cid).sum()) >= min_fg_pixels for cid in CLASS_META if cid in present
    )
    if not has_target:
        return None
    mask_path = out_root / split / "masks" / f"{idx}.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.write_bytes(m_bytes)
    return idx, split, mask_arr, mask_path


def _download_image(split: str, idx: int, out_root: Path) -> Path:
    img_folder = f"urban:rural {split} images"
    img_path = out_root / split / "images" / f"{idx}.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if not img_path.exists():
        img_url = f"{BASE_URL}/{quote(img_folder)}/{idx}.png"
        img_path.write_bytes(_fetch_bytes(img_url))
    return img_path


def download_loveda_subset(
    out_dir: str | Path = "data/loveda_subset",
    manifest_out: str | Path = "data/loveda_manifest.jsonl",
    max_train_scan: int = 350,
    max_val_scan: int = 120,
    max_train_keep: int = 140,
    max_val_keep: int = 40,
) -> Dict[str, int]:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, str]] = []
    counts: Dict[str, int] = {"images": 0, "triplets": 0}

    for split, scan_n, keep_n in [
        ("train", max_train_scan, max_train_keep),
        ("val", max_val_scan, max_val_keep),
    ]:
        candidates = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [
                pool.submit(_process_candidate, split, i, out_root)
                for i in range(scan_n)
            ]
            for f in as_completed(futs):
                res = f.result()
                if res is not None:
                    candidates.append(res)

        # Prioritize water-containing scenes first so rivers/water bodies are well represented
        candidates.sort(
            key=lambda x: (
                int((x[2] == 4).sum()) > 1024,
                int((x[2] == 6).sum()) > 1024,
                -x[0],
            ),
            reverse=True,
        )
        selected = candidates[:keep_n]

        # Download corresponding 1024x1024 RGB images in parallel
        img_paths: Dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            fut_map = {
                pool.submit(_download_image, split, item[0], out_root): item[0]
                for item in selected
            }
            for f in as_completed(fut_map):
                idx = fut_map[f]
                img_paths[idx] = f.result()

        bin_dir = out_root / split / "binary_masks"
        bin_dir.mkdir(parents=True, exist_ok=True)

        for idx, sp, mask_arr, _ in selected:
            img_path = img_paths[idx]
            counts["images"] += 1
            present = set(np.unique(mask_arr).tolist())

            for cid, meta in CLASS_META.items():
                cls_mask = (mask_arr == cid).astype(np.uint8)
                if int(cls_mask.sum()) < 1024:
                    continue
                cname = str(meta["name"])
                templates = list(meta["templates"])  # type: ignore[arg-type]

                if cname == "building" and 6 in present:
                    query = "Highlight buildings surrounded by vegetation."
                elif cname == "agriculture" and 4 in present:
                    query = "Identify agricultural fields near water bodies."
                elif cname == "road" and 6 in present:
                    query = "Segment roads passing through forest regions."
                else:
                    query = templates[idx % len(templates)]

                bin_path = bin_dir / f"{sp}_{idx}_{cname}.png"
                Image.fromarray(cls_mask * 255).save(bin_path)

                records.append(
                    {
                        "image_path": str(img_path.resolve()),
                        "mask_path": str(bin_path.resolve()),
                        "query": query,
                        "region_id": f"loveda_{sp}_{idx}",
                        "category": cname,
                        "split": "train" if sp == "train" else "val",
                    }
                )
                counts["triplets"] += 1
                counts[cname] = counts.get(cname, 0) + 1

    man_path = Path(manifest_out)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    with man_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download balanced LoveDA subset.")
    parser.add_argument("--out-dir", type=str, default="data/loveda_subset")
    parser.add_argument("--manifest-out", type=str, default="data/loveda_manifest.jsonl")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = download_loveda_subset(args.out_dir, args.manifest_out)
    print("Downloaded LoveDA subset:", json.dumps(res, indent=2))
