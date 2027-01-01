"""Dataset abstractions for text-guided geospatial segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from preprocessing.augmentation import JointSegAugmentor
from preprocessing.image_loader import image_to_tensor, load_satellite_image
from preprocessing.prompt_augmentation import QueryPromptAugmentor


@dataclass
class TripletRecord:
    """Single (image, query, mask) supervision record with sensor and region metadata."""

    image_path: str
    mask_path: Optional[str]
    query: str
    region_id: str = "default"
    category: str = "unknown"
    split: Optional[str] = None
    sensor: str = "optical_rgb"
    spectral_path: Optional[str] = None
    sar_path: Optional[str] = None
    is_negative: bool = False
    acquisition_date: Optional[str] = None
    crs: Optional[str] = None


def load_triplet_manifest(manifest_path: str | Path) -> List[TripletRecord]:
    """Load JSONL manifest preserving backward compatibility and sensor metadata."""
    path = Path(manifest_path)
    records: List[TripletRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records.append(
                TripletRecord(
                    image_path=item["image_path"],
                    mask_path=item["mask_path"],
                    query=item["query"],
                    region_id=str(item.get("region_id", "default")),
                    category=str(item.get("category", "unknown")),
                    split=item.get("split"),
                    sensor=str(item.get("sensor", "optical_rgb")),
                    spectral_path=item.get("spectral_path"),
                    sar_path=item.get("sar_path"),
                    is_negative=bool(
                        item.get("is_negative", False)
                        or str(item.get("category", "")).startswith("neg_")
                    ),
                    acquisition_date=item.get("acquisition_date"),
                    crs=item.get("crs"),
                )
            )
    return records


def split_manifest_by_region(
    records: Sequence[TripletRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[TripletRecord], List[TripletRecord], List[TripletRecord]]:
    """Use predefined train/val/test splits if complete, else split by geographical region_id."""
    explicit_splits = {r.split for r in records if r.split in {"train", "val", "test"}}
    if explicit_splits == {"train", "val", "test"}:
        return (
            [r for r in records if r.split == "train"],
            [r for r in records if r.split == "val"],
            [r for r in records if r.split == "test"],
        )

    regions = sorted({r.region_id for r in records})
    rng = np.random.default_rng(seed)
    rng.shuffle(regions)

    n = len(regions)
    if n < 3:
        # Fallback if manifest lacks multiple region IDs: group by image_path
        by_img: Dict[str, List[TripletRecord]] = {}
        for r in records:
            by_img.setdefault(r.image_path, []).append(r)
        img_keys = sorted(by_img.keys())
        rng.shuffle(img_keys)
        n_img = len(img_keys)
        t_end = max(1, int(round(n_img * train_ratio)))
        v_end = max(t_end + 1, int(round(n_img * (train_ratio + val_ratio))))
        train_k = set(img_keys[:t_end])
        val_k = set(img_keys[t_end:v_end])
        return (
            [r for k in train_k for r in by_img[k]],
            [r for k in val_k for r in by_img[k]],
            [r for k in img_keys if k not in train_k and k not in val_k for r in by_img[k]],
        )

    t_end = max(1, int(round(n * train_ratio)))
    v_end = max(t_end + 1, int(round(n * (train_ratio + val_ratio))))
    train_regions = set(regions[:t_end])
    val_regions = set(regions[t_end:v_end])

    train = [r for r in records if r.region_id in train_regions]
    val = [r for r in records if r.region_id in val_regions]
    test = [
        r
        for r in records
        if r.region_id not in train_regions and r.region_id not in val_regions
    ]
    return train, val, test


class GeoTextTripletDataset(Dataset):
    """PyTorch Dataset for (satellite_image, natural_language_query, binary_mask) triplets."""

    def __init__(
        self,
        records: Sequence[TripletRecord],
        image_size: int = 256,
        augmentor: Optional[JointSegAugmentor] = None,
        prompt_augmentor: Optional[QueryPromptAugmentor] = None,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.augmentor = augmentor
        self.prompt_augmentor = prompt_augmentor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        with Image.open(rec.image_path) as img_file:
            image = np.array(img_file.convert("RGB"), dtype=np.uint8)

        if rec.mask_path is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            with Image.open(rec.mask_path) as m_img:
                mask_arr = np.array(m_img.convert("L"), dtype=np.uint8)
            mask = (mask_arr > 0).astype(np.uint8)

        if self.augmentor is not None:
            image, mask = self.augmentor(image, mask)
        else:
            if image.shape[:2] != (self.image_size, self.image_size):
                image = cv2.resize(
                    image,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
            if mask.shape[:2] != (self.image_size, self.image_size):
                mask = cv2.resize(
                    mask,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_NEAREST,
                )

        img_tensor = image_to_tensor(image)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        query = (
            self.prompt_augmentor(rec.query, rec.category)
            if self.prompt_augmentor is not None
            else rec.query
        )

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "query": query,
            "region_id": rec.region_id,
            "category": rec.category,
        }


class SyntheticGeoSmokeDataset(Dataset):
    """Deterministic synthetic geospatial scenes ONLY for pipeline smoke-testing.

    Generates multi-object scenes (rivers, buildings, roads, forests) and pairs
    each scene with multiple distinct queries so query-conditioning can be verified
    without fabricating real-world benchmark claims.
    """

    QUERY_TEMPLATES = {
        "river": [
            "Segment all rivers in this satellite image.",
            "Highlight water bodies and river channels.",
        ],
        "building": [
            "Identify buildings and urban structures.",
            "Segment rectangular rooftops and buildings.",
        ],
        "road": [
            "Segment roads passing through the region.",
            "Highlight linear road networks.",
        ],
        "forest": [
            "Segment dense forest and vegetation regions.",
            "Highlight wooded canopy areas.",
        ],
    }

    def __init__(
        self,
        num_samples: int = 32,
        image_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.seed = seed
        self.categories = ("river", "building", "road", "forest")

    def __len__(self) -> int:
        return self.num_samples

    def _render_scene(
        self, idx: int
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        rng = np.random.default_rng(self.seed + idx)
        s = self.image_size

        # Base agricultural / soil background texture
        img = np.zeros((s, s, 3), dtype=np.uint8)
        img[:, :, 0] = rng.integers(110, 145)
        img[:, :, 1] = rng.integers(100, 135)
        img[:, :, 2] = rng.integers(70, 95)
        noise = rng.normal(0, 6, size=(s, s, 3))
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        masks = {c: np.zeros((s, s), dtype=np.uint8) for c in self.categories}

        # 1. Forest patches (dark green textured circles)
        for _ in range(int(rng.integers(2, 5))):
            cx = int(rng.integers(24, s - 24))
            cy = int(rng.integers(24, s - 24))
            rx = int(rng.integers(18, max(22, s // 5)))
            ry = int(rng.integers(18, max(22, s // 5)))
            cv2.ellipse(img, (cx, cy), (rx, ry), int(rng.integers(0, 180)), 0, 360, (34, 95, 42), -1)
            cv2.ellipse(masks["forest"], (cx, cy), (rx, ry), 0, 0, 360, 1, -1)

        # 2. River (sinusoidal blue band)
        y_base = float(rng.uniform(s * 0.25, s * 0.75))
        amp = float(rng.uniform(12.0, 28.0))
        phase = float(rng.uniform(0, np.pi))
        thickness = int(rng.integers(10, 18))
        pts = np.array(
            [
                [x, int(np.clip(y_base + amp * np.sin(2 * np.pi * x / s + phase), 8, s - 8))]
                for x in range(0, s, 4)
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, (28, 72, 145), thickness=thickness)
        cv2.polylines(masks["river"], [pts], False, 1, thickness=thickness)

        # 3. Road (straight gray line)
        y1 = int(rng.integers(15, s - 15))
        y2 = int(rng.integers(15, s - 15))
        road_w = int(rng.integers(5, 9))
        cv2.line(img, (0, y1), (s - 1, y2), (165, 165, 168), thickness=road_w)
        cv2.line(masks["road"], (0, y1), (s - 1, y2), 1, thickness=road_w)

        # 4. Buildings (bright/terracotta rectangles)
        for _ in range(int(rng.integers(3, 7))):
            bw = int(rng.integers(14, 28))
            bh = int(rng.integers(14, 28))
            bx = int(rng.integers(10, s - bw - 10))
            by = int(rng.integers(10, s - bh - 10))
            color = (
                int(rng.integers(190, 235)),
                int(rng.integers(95, 195)),
                int(rng.integers(85, 185)),
            )
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1)
            cv2.rectangle(masks["building"], (bx, by), (bx + bw, by + bh), 1, -1)

        return img, masks

    def __getitem__(self, idx: int) -> Dict[str, object]:
        img, masks = self._render_scene(idx // len(self.categories))
        cat = self.categories[idx % len(self.categories)]
        templates = self.QUERY_TEMPLATES[cat]
        query = templates[(idx // len(self.categories)) % len(templates)]

        return {
            "image": image_to_tensor(img),
            "mask": torch.from_numpy(masks[cat]).unsqueeze(0).float(),
            "query": query,
            "region_id": f"synthetic_{idx // len(self.categories)}",
            "category": cat,
        }
