"""SAR-only and paired Optical-SAR dataset loaders for TextGeoSeg Contribution B."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.triplet_dataset import TripletRecord
from preprocessing.augmentation import JointSegAugmentor
from preprocessing.image_loader import HAS_RASTERIO, image_to_tensor

if HAS_RASTERIO:
    import rasterio


class SARTripletDataset(Dataset):
    """Loads 1-band (VV) or 2-band (VV, VH) SAR GeoTIFFs paired with text & masks."""

    def __init__(
        self,
        records: Sequence[TripletRecord],
        image_size: int = 256,
        augmentor: Optional[JointSegAugmentor] = None,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def load_sar_array(sar_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """Read 1- or 2-band SAR GeoTIFF into (H, W, 2) float32 + (2,) band_mask."""
        if not HAS_RASTERIO:
            raise ImportError("rasterio is required to read SAR GeoTIFFs.")
        with rasterio.open(sar_path) as src:
            arr = src.read().astype(np.float32)  # (C, H, W)
        c, h, w = arr.shape
        if c == 1:
            out = np.zeros((h, w, 2), dtype=np.float32)
            out[:, :, 0] = arr[0]
            bmask = np.array([1.0, 0.0], dtype=np.float32)
        else:
            out = np.transpose(arr[:2], (1, 2, 0)).astype(np.float32)
            bmask = np.array([1.0, 1.0], dtype=np.float32)
        return out, bmask

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        sar_src = rec.sar_path or rec.image_path
        sar, sar_bmask = self.load_sar_array(sar_src)

        if rec.mask_path is None:
            mask = np.zeros(sar.shape[:2], dtype=np.uint8)
        else:
            with Image.open(rec.mask_path) as m_img:
                mask = (np.array(m_img.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)

        s = self.image_size
        if sar.shape[:2] != (s, s):
            sar = cv2.resize(sar, (s, s), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

        if self.augmentor is not None:
            rng = self.augmentor.rng
            if rng.random() < self.augmentor.hflip_prob:
                sar = np.ascontiguousarray(sar[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if rng.random() < self.augmentor.vflip_prob:
                sar = np.ascontiguousarray(sar[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])

        return {
            "sar": torch.from_numpy(np.transpose(sar, (2, 0, 1)).copy()).float(),
            "sar_band_mask": torch.from_numpy(sar_bmask).float(),
            "mask": torch.from_numpy(mask).unsqueeze(0).float(),
            "query": rec.query,
            "region_id": rec.region_id,
            "category": rec.category,
        }
