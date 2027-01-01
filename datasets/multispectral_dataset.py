"""Multispectral optical dataset supporting mixed RGB and 6-band Sentinel-2 GeoTIFFs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from datasets.triplet_dataset import TripletRecord
from preprocessing.augmentation import JointSegAugmentor
from preprocessing.image_loader import HAS_RASTERIO, image_to_tensor
from preprocessing.prompt_augmentation import QueryPromptAugmentor

if HAS_RASTERIO:
    import rasterio


class MultispectralTripletDataset(Dataset):
    """Loads RGB imagery plus optional real NIR/SWIR bands without fabricating missing bands.

    Supports both:
      - Standard RGB records (`spectral_path=None`): returns zeroed `extra_bands` and `band_mask=[0, 0, 0]`.
      - 6-band Sentinel-2 GeoTIFF records (`B2, B3, B4, B8, B11, B12`): extracts true-color RGB
        plus real `[B8 (NIR), B11 (SWIR1), B12 (SWIR2)]` scaled to `[0, 1]` and `band_mask=[1, 1, 1]`.
    """

    def __init__(
        self,
        records: Sequence[TripletRecord],
        image_size: int = 256,
        augmentor: Optional[JointSegAugmentor] = None,
        num_extra_bands: int = 3,
        prompt_augmentor: Optional[QueryPromptAugmentor] = None,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.augmentor = augmentor
        self.num_extra_bands = num_extra_bands
        self.prompt_augmentor = prompt_augmentor

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _load_6band_s2(tif_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Load 6-band Sentinel-2 GeoTIFF into (rgb_uint8, extra_bands_float01)."""
        if not HAS_RASTERIO:
            raise ImportError("rasterio is required to read 6-band Sentinel-2 GeoTIFFs.")
        with rasterio.open(tif_path) as src:
            # Expected bands: 1=B2(Blue), 2=B3(Green), 3=B4(Red), 4=B8(NIR), 5=B11(SWIR1), 6=B12(SWIR2)
            data = src.read().astype(np.float32)  # (C, H, W)
        rgb_raw = np.transpose(data[[2, 1, 0]], (1, 2, 0))
        lo, hi = np.percentile(rgb_raw, (2.0, 98.0))
        rgb_01 = np.clip((rgb_raw - lo) / max(1e-3, hi - lo), 0.0, 1.0)
        rgb_u8 = (np.power(rgb_01, 0.85) * 255.0).astype(np.uint8)

        extra_raw = np.transpose(data[3:6], (1, 2, 0))  # (H, W, 3) -> [B8, B11, B12]
        # Scale reflectance consistently using robust per-scene 99th percentile
        hi_e = float(np.percentile(extra_raw, 99.0))
        extra_01 = np.clip(extra_raw / max(1.0, hi_e), 0.0, 1.0).astype(np.float32)
        return rgb_u8, extra_01

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        spectral_path = getattr(rec, "spectral_path", None)

        if spectral_path and Path(spectral_path).exists():
            image, extra = self._load_6band_s2(spectral_path)
            band_mask = np.ones((self.num_extra_bands,), dtype=np.float32)
        else:
            with Image.open(rec.image_path) as img_file:
                image = np.array(img_file.convert("RGB"), dtype=np.uint8)
            h, w = image.shape[:2]
            extra = np.zeros((h, w, self.num_extra_bands), dtype=np.float32)
            band_mask = np.zeros((self.num_extra_bands,), dtype=np.float32)

        if rec.mask_path is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            with Image.open(rec.mask_path) as m_img:
                mask_arr = np.array(m_img.convert("L"), dtype=np.uint8)
            mask = (mask_arr > 0).astype(np.uint8)

        # Synchronized geometric resize/augmentation across RGB, extra_bands, and mask
        s = self.image_size
        if self.augmentor is not None:
            h, w = image.shape[:2]
            # Apply deterministic-seed crop/flip matching JointSegAugmentor logic across RGB+extra+mask
            rng = self.augmentor.rng
            if self.augmentor.native_crop and h > s and w > s and rng.random() < self.augmentor.native_crop_prob:
                crop_size = s
                if rng.random() < 0.35 and min(h, w) >= int(s * 1.6):
                    crop_size = int(rng.integers(s, min(h, w) + 1))
                if rng.random() < self.augmentor.fg_crop_prob:
                    ys, xs = np.where(mask > 0)
                    if len(ys) > 0:
                        sel = int(rng.integers(0, len(ys)))
                        cy, cx = int(ys[sel]), int(xs[sel])
                        jitter = crop_size // 4
                        cy += int(rng.integers(-jitter, jitter + 1))
                        cx += int(rng.integers(-jitter, jitter + 1))
                        y0 = int(np.clip(cy - crop_size // 2, 0, h - crop_size))
                        x0 = int(np.clip(cx - crop_size // 2, 0, w - crop_size))
                    else:
                        y0 = int(rng.integers(0, h - crop_size + 1))
                        x0 = int(rng.integers(0, w - crop_size + 1))
                else:
                    y0 = int(rng.integers(0, h - crop_size + 1))
                    x0 = int(rng.integers(0, w - crop_size + 1))
                image = np.ascontiguousarray(image[y0 : y0 + crop_size, x0 : x0 + crop_size])
                extra = np.ascontiguousarray(extra[y0 : y0 + crop_size, x0 : x0 + crop_size])
                mask = np.ascontiguousarray(mask[y0 : y0 + crop_size, x0 : x0 + crop_size])

            if image.shape[:2] != (s, s):
                image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
                extra = cv2.resize(extra, (s, s), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

            if rng.random() < self.augmentor.hflip_prob:
                image = np.ascontiguousarray(image[:, ::-1])
                extra = np.ascontiguousarray(extra[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if rng.random() < self.augmentor.vflip_prob:
                image = np.ascontiguousarray(image[::-1, :])
                extra = np.ascontiguousarray(extra[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            if rng.random() < self.augmentor.rot90_prob:
                k = int(rng.integers(1, 4))
                image = np.ascontiguousarray(np.rot90(image, k=k))
                extra = np.ascontiguousarray(np.rot90(extra, k=k))
                mask = np.ascontiguousarray(np.rot90(mask, k=k))
        else:
            if image.shape[:2] != (s, s):
                image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
                extra = cv2.resize(extra, (s, s), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

        rgb_01 = torch.from_numpy(
            np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1)).copy()
        ).float()
        img_tensor = image_to_tensor(image)
        extra_tensor = torch.from_numpy(np.transpose(extra, (2, 0, 1)).copy()).float()
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        query = (
            self.prompt_augmentor(rec.query, rec.category)
            if self.prompt_augmentor is not None
            else rec.query
        )

        return {
            "image": img_tensor,
            "rgb_01": rgb_01,
            "extra_bands": extra_tensor,
            "band_mask": torch.from_numpy(band_mask).float(),
            "mask": mask_tensor,
            "query": query,
            "region_id": rec.region_id,
            "category": rec.category,
        }
