"""Download and prepare RefSegRS dataset into a TextGeoSeg JSONL manifest.

RefSegRS (CC-BY-4.0) provides aerial/remote-sensing images paired with
natural-language referring expressions and pixel-level binary masks.
Source: https://huggingface.co/datasets/JessicaYuan/RefSegRS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List
import zipfile

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def download_refsegrs(target_dir: str | Path) -> Path:
    """Download and extract RefSegRS.zip from HuggingFace into target_dir."""
    from huggingface_hub import hf_hub_download

    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = hf_hub_download(
        repo_id="JessicaYuan/RefSegRS",
        filename="RefSegRS.zip",
        repo_type="dataset",
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    return _locate_refsegrs_root(dest)


def _locate_refsegrs_root(root: Path) -> Path:
    """Locate the directory containing images/ and masks/ inside an extracted archive."""
    if (root / "images").exists() and (root / "masks").exists():
        return root
    for sub in root.rglob("images"):
        if sub.is_dir() and (sub.parent / "masks").is_dir():
            return sub.parent
    raise FileNotFoundError(
        f"Expected 'images/' and 'masks/' subdirectories under {root}."
    )


def convert_refsegrs_folder(
    dataset_root: str | Path,
    output_manifest: str | Path,
) -> Dict[str, int]:
    """Convert an extracted local RefSegRS directory into a TextGeoSeg JSONL manifest."""
    root = _locate_refsegrs_root(Path(dataset_root))
    out_path = Path(output_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    images_dir = root / "images"
    masks_dir = root / "masks"

    records: List[Dict[str, str]] = []
    txt_candidates = sorted(root.glob("output_phrase_*.txt")) or sorted(root.glob("*.txt"))
    json_candidates = sorted(root.glob("*.json"))

    if txt_candidates:
        seen = set()
        for tp in txt_candidates:
            if tp.name.lower().startswith("readme"):
                continue
            stem_lower = tp.stem.lower()
            split_name = (
                "train"
                if "train" in stem_lower
                else ("val" if "val" in stem_lower else ("test" if "test" in stem_lower else "all"))
            )
            for line in tp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) < 2:
                    continue
                img_stem = Path(parts[0]).stem
                query = parts[1].strip()
                img_matches = list(images_dir.glob(f"{img_stem}.*"))
                msk_matches = list(masks_dir.glob(f"{img_stem}.*"))
                if not img_matches or not msk_matches or not query:
                    continue
                key = (str(img_matches[0]), query, split_name)
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    {
                        "image_path": str(img_matches[0].resolve()),
                        "mask_path": str(msk_matches[0].resolve()),
                        "query": query,
                        "region_id": img_stem,
                        "category": "referring",
                        "split": split_name,
                    }
                )
    elif json_candidates:
        for jp in json_candidates:
            data = json.loads(jp.read_text(encoding="utf-8"))
            items = data if isinstance(data, list) else data.get("annotations", [])
            for item in items:
                img_name = item.get("image") or item.get("img_name") or item.get("file_name")
                msk_name = item.get("mask") or item.get("mask_name") or img_name
                query = item.get("phrase") or item.get("query") or item.get("sentence")
                if not (img_name and msk_name and query):
                    continue
                img_p = images_dir / img_name
                msk_p = masks_dir / msk_name
                if img_p.exists() and msk_p.exists():
                    records.append(
                        {
                            "image_path": str(img_p.resolve()),
                            "mask_path": str(msk_p.resolve()),
                            "query": str(query).strip(),
                            "region_id": Path(img_name).stem,
                            "category": str(item.get("category", "referring")),
                            "split": str(item.get("split", "all")),
                        }
                    )

    if not records:
        raise RuntimeError(f"No valid (image, mask, query) triplets parsed from {root}.")

    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    counts: Dict[str, int] = {"total": len(records)}
    for r in records:
        sp = r.get("split", "all")
        counts[sp] = counts.get(sp, 0) + 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download/convert RefSegRS into TextGeoSeg JSONL manifest.")
    parser.add_argument("--dataset-root", type=str, default="data/RefSegRS")
    parser.add_argument("--output-manifest", type=str, default="data/refsegrs_manifest.jsonl")
    parser.add_argument("--download", action="store_true", help="Download RefSegRS.zip (~2.97 GB) from HuggingFace.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root_dir: Path | str = args.dataset_root
    if args.download:
        root_dir = download_refsegrs(args.dataset_root)
    summary = convert_refsegrs_folder(root_dir, args.output_manifest)
    print("Converted RefSegRS:", json.dumps(summary, indent=2))
