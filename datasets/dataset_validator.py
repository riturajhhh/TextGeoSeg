"""Dataset integrity and anti-leakage validator for TextGeoSeg manifests."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from PIL import Image

try:
    import rasterio

    HAS_RASTERIO = True
except ImportError:
    rasterio = None  # type: ignore[assignment]
    HAS_RASTERIO = False


@dataclass
class ValidationReport:
    """Summary of dataset validation checks across a JSONL manifest."""

    total_records: int = 0
    valid_records: int = 0
    missing_images: List[str] = field(default_factory=list)
    missing_masks: List[str] = field(default_factory=list)
    ambiguous_null_masks: List[int] = field(default_factory=list)
    invalid_prompts: List[int] = field(default_factory=list)
    dimension_mismatches: List[str] = field(default_factory=list)
    invalid_crs_or_transform: List[str] = field(default_factory=list)
    duplicate_triplets: int = 0
    split_region_overlaps: List[str] = field(default_factory=list)
    split_image_overlaps: List[str] = field(default_factory=list)
    empty_positive_masks: List[str] = field(default_factory=list)
    sensor_counts: Dict[str, int] = field(default_factory=dict)
    split_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return (
            len(self.missing_images) == 0
            and len(self.missing_masks) == 0
            and len(self.ambiguous_null_masks) == 0
            and len(self.invalid_prompts) == 0
            and len(self.dimension_mismatches) == 0
            and len(self.invalid_crs_or_transform) == 0
            and len(self.split_region_overlaps) == 0
            and len(self.split_image_overlaps) == 0
        )


def validate_manifest(
    manifest_path: str | Path,
    check_rasters: bool = True,
    require_explicit_negative_flag: bool = False,
    max_raster_checks: Optional[int] = None,
) -> ValidationReport:
    """Validate manifest integrity, geometry alignment, and train/val/test split isolation."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    report = ValidationReport()
    seen_triplets: Set[tuple[str, Optional[str], str]] = set()
    regions_by_split: Dict[str, Set[str]] = {}
    images_by_split: Dict[str, Set[str]] = {}
    sensor_counter: Counter[str] = Counter()
    split_counter: Counter[str] = Counter()

    raster_checked = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item: Dict[str, Any] = json.loads(line)
            report.total_records += 1

            img_p = Path(item["image_path"])
            msk_raw = item.get("mask_path")
            query = str(item.get("query", "")).strip()
            region_id = str(item.get("region_id", "default"))
            split = str(item.get("split", "unspecified"))
            sensor = str(item.get("sensor", "optical_rgb"))
            is_negative = bool(
                item.get("is_negative", False)
                or str(item.get("category", "")).startswith("neg_")
            )

            sensor_counter[sensor] += 1
            split_counter[split] += 1

            if len(query) < 2:
                report.invalid_prompts.append(idx)

            key = (str(img_p), str(msk_raw) if msk_raw else None, query)
            if key in seen_triplets:
                report.duplicate_triplets += 1
            seen_triplets.add(key)

            regions_by_split.setdefault(split, set()).add(region_id)
            images_by_split.setdefault(split, set()).add(str(img_p.resolve()))

            ok = True
            if not img_p.exists():
                report.missing_images.append(str(img_p))
                ok = False

            if msk_raw is None:
                if require_explicit_negative_flag and not is_negative:
                    report.ambiguous_null_masks.append(idx)
                    ok = False
            else:
                msk_p = Path(msk_raw)
                if not msk_p.exists():
                    report.missing_masks.append(str(msk_p))
                    ok = False

            # Check raster dimensions, band counts, and CRS/transform when requested
            if (
                check_rasters
                and ok
                and (max_raster_checks is None or raster_checked < max_raster_checks)
            ):
                raster_checked += 1
                try:
                    if img_p.suffix.lower() in {".tif", ".tiff"} and HAS_RASTERIO:
                        with rasterio.open(img_p) as src:
                            ih, iw = src.height, src.width
                            if src.count < 1:
                                report.invalid_crs_or_transform.append(str(img_p))
                                ok = False
                            if src.crs is not None and src.transform is None:
                                report.invalid_crs_or_transform.append(str(img_p))
                                ok = False
                    else:
                        with Image.open(img_p) as im:
                            iw, ih = im.size

                    if msk_raw is not None:
                        with Image.open(msk_raw) as m_im:
                            mw, mh = m_im.size
                            if (mw, mh) != (iw, ih):
                                report.dimension_mismatches.append(
                                    f"{img_p.name}: img={(iw, ih)} mask={(mw, mh)}"
                                )
                                ok = False
                except Exception as exc:
                    report.invalid_crs_or_transform.append(f"{img_p}: {exc}")
                    ok = False

            if ok:
                report.valid_records += 1

    # Check split leakage across train/val/test
    split_names = [s for s in ("train", "val", "test") if s in regions_by_split]
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            reg_ov = regions_by_split[s1] & regions_by_split[s2]
            if reg_ov:
                report.split_region_overlaps.append(
                    f"{s1}<->{s2}: {len(reg_ov)} regions ({sorted(reg_ov)[:3]})"
                )
            img_ov = images_by_split[s1] & images_by_split[s2]
            if img_ov:
                report.split_image_overlaps.append(
                    f"{s1}<->{s2}: {len(img_ov)} images"
                )

    report.sensor_counts = dict(sensor_counter)
    report.split_counts = dict(split_counter)
    return report
