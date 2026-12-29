"""Paired Optical + SAR dataset supporting mixed optical-only, SAR-only, and paired batches."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.sar_dataset import SARTripletDataset
from datasets.triplet_dataset import TripletRecord
from preprocessing.augmentation import JointSegAugmentor
from preprocessing.image_loader import image_to_tensor


class PairedSensorTripletDataset(Dataset):
    """Unified dataset returning optical RGB, optional NIR/SWIR, optional SAR VV/VH, and availability flags."""

    def __init__(
        self,
        records: Sequence[TripletRecord],
        image_size: int = 256,
        augmentor: Optional[JointSegAugmentor] = None,
        num_extra_bands: int = 3,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.augmentor = augmentor
        self.num_extra_bands = num_extra_bands

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        s = self.image_size

        # 1. Optical pathway (RGB + optional multispectral)
        has_optical = bool(rec.image_path and Path(rec.image_path).exists())
        if rec.spectral_path and Path(rec.spectral_path).exists():
            image, extra = MultispectralTripletDataset._load_6band_s2(rec.spectral_path)
            band_mask = np.ones((self.num_extra_bands,), dtype=np.float32)
            has_optical = True
        elif has_optical:
            with Image.open(rec.image_path) as img_file:
                image = np.array(img_file.convert("RGB"), dtype=np.uint8)
            extra = np.zeros((image.shape[0], image.shape[1], self.num_extra_bands), dtype=np.float32)
            band_mask = np.zeros((self.num_extra_bands,), dtype=np.float32)
        else:
            image = np.zeros((s, s, 3), dtype=np.uint8)
            extra = np.zeros((s, s, self.num_extra_bands), dtype=np.float32)
            band_mask = np.zeros((self.num_extra_bands,), dtype=np.float32)

        # 2. SAR pathway (VV, VH)
        has_sar = bool(rec.sar_path and Path(rec.sar_path).exists())
        if has_sar and rec.sar_path is not None:
            sar, sar_bmask = SARTripletDataset.load_sar_array(rec.sar_path)
        else:
            sar = np.zeros((image.shape[0], image.shape[1], 2), dtype=np.float32)
            sar_bmask = np.zeros((2,), dtype=np.float32)

        # 3. Mask
        if rec.mask_path is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        else:
            with Image.open(rec.mask_path) as m_img:
                mask = (np.array(m_img.convert("L"), dtype=np.uint8) > 0).astype(np.uint8)

        # Resize consistently
        if image.shape[:2] != (s, s):
            image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
            extra = cv2.resize(extra, (s, s), interpolation=cv2.INTER_LINEAR)
        if sar.shape[:2] != (s, s):
            sar = cv2.resize(sar, (s, s), interpolation=cv2.INTER_LINEAR)
        if mask.shape[:2] != (s, s):
            mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

        if self.augmentor is not None:
            rng = self.augmentor.rng
            if rng.random() < self.augmentor.hflip_prob:
                image = np.ascontiguousarray(image[:, ::-1])
                extra = np.ascontiguousarray(extra[:, ::-1])
                sar = np.ascontiguousarray(sar[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if rng.random() < self.augmentor.vflip_prob:
                image = np.ascontiguousarray(image[::-1, :])
                extra = np.ascontiguousarray(extra[::-1, :])
                sar = np.ascontiguousarray(sar[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])

        rgb_01 = torch.from_numpy(
            np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1)).copy()
        ).float()

        return {
            "image": image_to_tensor(image),
            "rgb_01": rgb_01,
            "extra_bands": torch.from_numpy(np.transpose(extra, (2, 0, 1)).copy()).float(),
            "band_mask": torch.from_numpy(band_mask).float(),
            "sar": torch.from_numpy(np.transpose(sar, (2, 0, 1)).copy()).float(),
            "sar_band_mask": torch.from_numpy(sar_bmask).float(),
            "has_optical": torch.tensor(float(has_optical), dtype=torch.float32),
            "has_sar": torch.tensor(float(has_sar), dtype=torch.float32),
            "mask": torch.from_numpy(mask).unsqueeze(0).float(),
            "query": rec.query,
            "region_id": rec.region_id,
            "category": rec.category,
        }
