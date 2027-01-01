"""Download and build the complete Colab multi-domain + paired Optical-SAR training manifest.

Combines:
  1. RefSegRS (referring expressions: 2,172 train / 431 val / 1,817 official test)
  2. LoveDA urban & rural high-res 1024x1024 land cover (buildings, roads, water,
     barren, forest, agriculture + hard negatives for false-positive suppression)
  3. S1S2-Water paired optical+SAR scenes (train tiles oversampled 4x)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.download_loveda_subset import download_loveda_subset
from datasets.prepare_refsegrs import convert_refsegrs_folder, download_refsegrs
from datasets.prepare_s1s2_water import build_s1s2_dataset

NEGATIVE_TEMPLATES: Dict[str, List[str]] = {
    "road": [
        "Segment all roads in this satellite image.",
        "Highlight paved roads and street networks.",
    ],
    "water": [
        "Segment all rivers and water bodies in this satellite image.",
        "Highlight rivers, lakes, and water channels.",
    ],
    "building": [
        "Segment all buildings and urban rooftops.",
        "Identify residential and commercial buildings.",
    ],
    "agriculture": [
        "Segment agricultural fields and cultivated cropland.",
        "Highlight farmland and farm plots.",
    ],
    "forest": [
        "Segment forest regions and dense tree canopy.",
        "Highlight wooded areas and vegetation.",
    ],
}


def build_hard_negatives(loveda_records: List[dict], max_per_cat: int = 45) -> List[dict]:
    """Generate verified negative prompts for scenes lacking specific land-cover classes."""
    by_image: Dict[str, dict] = {}
    for rec in loveda_records:
        if rec.get("split") != "train" or rec.get("is_negative", False):
            continue
        img = rec["image_path"]
        entry = by_image.setdefault(
            img, {"image_path": img, "region_id": rec["region_id"], "cats": set()}
        )
        entry["cats"].add(rec["category"])

    negs: List[dict] = []
    counts = {c: 0 for c in NEGATIVE_TEMPLATES}
    for img, info in sorted(by_image.items()):
        present = info["cats"]
        for cat, templates in NEGATIVE_TEMPLATES.items():
            if cat in present or counts[cat] >= max_per_cat:
                continue
            negs.append(
                {
                    "image_path": img,
                    "mask_path": None,
                    "query": templates[counts[cat] % len(templates)],
                    "region_id": f"{info['region_id']}_neg_{cat}",
                    "category": f"neg_{cat}",
                    "split": "train",
                    "sensor": "optical_rgb",
                    "is_negative": True,
                }
            )
            counts[cat] += 1
    return negs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare full Colab training manifest.")
    parser.add_argument("--loveda-train-keep", type=int, default=320)
    parser.add_argument("--loveda-val-keep", type=int, default=75)
    parser.add_argument("--s1s2-oversample", type=int, default=4)
    parser.add_argument("--output", type=str, default="data/colab_edge_prompt_manifest.jsonl")
    args = parser.parse_args()

    # 1. RefSegRS
    ref_manifest = Path("data/refsegrs_manifest.jsonl")
    if not ref_manifest.exists():
        ref_dir = Path("data/RefSegRS")
        if (ref_dir / "images").exists() and (ref_dir / "masks").exists():
            print("[1/3] Converting existing data/RefSegRS...", flush=True)
            convert_refsegrs_folder(ref_dir, ref_manifest)
        else:
            print("[1/3] Downloading RefSegRS...", flush=True)
            ref_root = download_refsegrs(ref_dir)
            convert_refsegrs_folder(ref_root, ref_manifest)
    else:
        print("[1/3] Using existing RefSegRS manifest.", flush=True)

    # 2. LoveDA subset (expanded for strong boundary & open-class coverage)
    loveda_manifest = Path("data/loveda_colab_manifest.jsonl")
    if not loveda_manifest.exists():
        print("[2/3] Downloading expanded LoveDA multi-class subset...", flush=True)
        download_loveda_subset(
            out_dir="data/loveda_subset",
            manifest_out=loveda_manifest,
            max_train_scan=max(600, args.loveda_train_keep * 2),
            max_val_scan=max(200, args.loveda_val_keep * 2),
            max_train_keep=args.loveda_train_keep,
            max_val_keep=args.loveda_val_keep,
        )
    else:
        print("[2/3] Using existing LoveDA Colab manifest.", flush=True)

    # 3. S1S2-Water paired optical+SAR
    s1s2_manifest = Path("data/s1s2_paired_manifest.jsonl")
    if not s1s2_manifest.exists():
        print("[3/3] Downloading S1S2-Water paired Optical+SAR tiles...", flush=True)
        build_s1s2_dataset(
            train_scenes=["1", "5", "6", "7"],
            val_scenes=["8", "9"],
            out_dir="data/s1s2_water_paired",
            manifest_out=s1s2_manifest,
        )
    else:
        print("[3/3] Using existing S1S2 paired manifest.", flush=True)

    ref_rows = [json.loads(l) for l in ref_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    loveda_rows = [json.loads(l) for l in loveda_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    s1s2_rows = [json.loads(l) for l in s1s2_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    hard_negs = build_hard_negatives(loveda_rows, max_per_cat=45)
    s1_train = [r for r in s1s2_rows if r.get("split") == "train"]
    s1_val = [r for r in s1s2_rows if r.get("split") == "val"]

    merged = ref_rows + loveda_rows + hard_negs + s1_val + (s1_train * max(1, args.s1s2_oversample))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r) + "\n")

    from collections import Counter

    print(
        f"Prepared {len(merged)} total triplets -> {out_path}\n"
        f"Splits: {dict(Counter(r.get('split') for r in merged))}\n"
        f"Categories: {dict(Counter(r.get('category') for r in merged))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
