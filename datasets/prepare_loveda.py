"""Prepare LoveDA semantic land-cover dataset into TextGeoSeg query-mask triplets.

LoveDA classes:
  1: Background (ignored), 2: Building, 3: Road, 4: Water, 5: Barren, 6: Forest, 7: Agriculture.
Note: Semantic class masks are converted into binary per-category masks paired with
diverse natural-language templates and spatial-context queries when co-occurring classes exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

LOVEDA_CLASSES: Dict[int, Dict[str, object]] = {
    2: {
        "name": "building",
        "templates": [
            "Segment all buildings in this satellite image.",
            "Identify urban structures and building rooftops.",
        ],
    },
    3: {
        "name": "road",
        "templates": [
            "Segment roads and transportation pathways.",
            "Highlight road networks across the scene.",
        ],
    },
    4: {
        "name": "water",
        "templates": [
            "Segment all rivers, lakes, and water bodies.",
            "Highlight water bodies in this satellite image.",
        ],
    },
    5: {
        "name": "barren",
        "templates": [
            "Segment barren land and exposed soil areas.",
            "Identify uncultivated barren ground regions.",
        ],
    },
    6: {
        "name": "forest",
        "templates": [
            "Segment forest regions and dense tree canopy.",
            "Highlight woodland and forested land cover.",
        ],
    },
    7: {
        "name": "agriculture",
        "templates": [
            "Segment agricultural fields and cultivated cropland.",
            "Identify farmland and agricultural parcels.",
        ],
    },
}


def convert_loveda_split(
    loveda_root: str | Path,
    output_manifest: str | Path,
    binary_mask_dir: str | Path,
    min_fg_pixels: int = 256,
) -> Dict[str, int]:
    """Convert LoveDA Train/Val folders (Urban & Rural domains) into JSONL triplets."""
    root = Path(loveda_root)
    mask_out_dir = Path(binary_mask_dir)
    mask_out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = Path(output_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, str]] = []
    # LoveDA layout: <split>/<Urban|Rural>/images_png/*.png & masks_png/*.png
    for domain_dir in sorted(root.glob("*/*")):
        img_dir = domain_dir / "images_png"
        msk_dir = domain_dir / "masks_png"
        if not (img_dir.exists() and msk_dir.exists()):
            continue

        split_name = domain_dir.parent.name.lower()
        domain_name = domain_dir.name.lower()

        for img_path in sorted(img_dir.glob("*.png")):
            msk_path = msk_dir / img_path.name
            if not msk_path.exists():
                continue
            label_map = np.array(Image.open(msk_path), dtype=np.uint8)
            present_ids = set(np.unique(label_map).tolist())

            for cls_id, meta in LOVEDA_CLASSES.items():
                cls_mask = (label_map == cls_id).astype(np.uint8)
                if int(cls_mask.sum()) < min_fg_pixels:
                    continue

                cls_name = str(meta["name"])
                templates = list(meta["templates"])  # type: ignore[arg-type]

                # Add context-enriched query when co-occurring land cover is present
                if cls_name == "building" and 6 in present_ids:
                    query = "Highlight buildings in a vegetated or forested region."
                elif cls_name == "agriculture" and 4 in present_ids:
                    query = "Identify agricultural fields in scenes containing water bodies."
                elif cls_name == "road" and 6 in present_ids:
                    query = "Segment roads passing near or through forest regions."
                else:
                    query = templates[hash(img_path.stem) % len(templates)]

                bin_name = f"{split_name}_{domain_name}_{img_path.stem}_{cls_name}.png"
                bin_path = mask_out_dir / bin_name
                Image.fromarray(cls_mask * 255).save(bin_path)

                records.append(
                    {
                        "image_path": str(img_path.resolve()),
                        "mask_path": str(bin_path.resolve()),
                        "query": query,
                        "region_id": f"{domain_name}_{img_path.stem}",
                        "category": cls_name,
                        "split": split_name,
                    }
                )

    with out_manifest.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return {"total_triplets": len(records)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert LoveDA into TextGeoSeg JSONL manifest.")
    parser.add_argument("--loveda-root", type=str, required=True)
    parser.add_argument("--output-manifest", type=str, default="data/loveda_manifest.jsonl")
    parser.add_argument("--binary-mask-dir", type=str, default="data/loveda_binary_masks")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = convert_loveda_split(
        args.loveda_root, args.output_manifest, args.binary_mask_dir
    )
    print("Converted LoveDA:", json.dumps(res, indent=2))
