"""Paired spatial and photometric augmentations for satellite image-mask pairs."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class JointSegAugmentor:
    """Applies synchronized geometric transforms to (image, mask) and photometric jitter to image.

    Supports native-resolution foreground-aware random cropping so training preserves
    1:1 satellite pixel boundaries matching tiled inference.
    """

    def __init__(
        self,
        image_size: int = 256,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        rot90_prob: float = 0.5,
        brightness_jitter: float = 0.15,
        native_crop: bool = True,
        native_crop_prob: float = 0.55,
        fg_crop_prob: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.image_size = image_size
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rot90_prob = rot90_prob
        self.brightness_jitter = brightness_jitter
        self.native_crop = native_crop
        self.native_crop_prob = native_crop_prob
        self.fg_crop_prob = fg_crop_prob
        self.rng = np.random.default_rng(seed)

    def _crop_or_resize(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        s = self.image_size
        # Mix 1:1 native crops (sharp boundaries) with zoomed-out scene crops (global river/basin context)
        if self.native_crop and h > s and w > s and self.rng.random() < self.native_crop_prob:
            crop_size = s
            if self.rng.random() < 0.35 and min(h, w) >= int(s * 1.6):
                crop_size = int(self.rng.integers(s, min(h, w) + 1))

            if self.rng.random() < self.fg_crop_prob:
                ys, xs = np.where(mask > 0)
                if len(ys) > 0:
                    idx = int(self.rng.integers(0, len(ys)))
                    cy, cx = int(ys[idx]), int(xs[idx])
                    jitter = crop_size // 4
                    cy += int(self.rng.integers(-jitter, jitter + 1))
                    cx += int(self.rng.integers(-jitter, jitter + 1))
                    y0 = int(np.clip(cy - crop_size // 2, 0, h - crop_size))
                    x0 = int(np.clip(cx - crop_size // 2, 0, w - crop_size))
                    img_c = image[y0 : y0 + crop_size, x0 : x0 + crop_size]
                    msk_c = mask[y0 : y0 + crop_size, x0 : x0 + crop_size]
                    if crop_size != s:
                        img_c = cv2.resize(img_c, (s, s), interpolation=cv2.INTER_LINEAR)
                        msk_c = cv2.resize(msk_c, (s, s), interpolation=cv2.INTER_NEAREST)
                    return np.ascontiguousarray(img_c), np.ascontiguousarray(msk_c)

            y0 = int(self.rng.integers(0, h - crop_size + 1))
            x0 = int(self.rng.integers(0, w - crop_size + 1))
            img_c = image[y0 : y0 + crop_size, x0 : x0 + crop_size]
            msk_c = mask[y0 : y0 + crop_size, x0 : x0 + crop_size]
            if crop_size != s:
                img_c = cv2.resize(img_c, (s, s), interpolation=cv2.INTER_LINEAR)
                msk_c = cv2.resize(msk_c, (s, s), interpolation=cv2.INTER_NEAREST)
            return np.ascontiguousarray(img_c), np.ascontiguousarray(msk_c)

        if (h, w) != (s, s):
            image = cv2.resize(image, (s, s), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)
        return image, mask

    def __call__(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        image, mask = self._crop_or_resize(image, mask)

        if self.rng.random() < self.hflip_prob:
            image = np.ascontiguousarray(image[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])

        if self.rng.random() < self.vflip_prob:
            image = np.ascontiguousarray(image[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])

        if self.rng.random() < self.rot90_prob:
            k = int(self.rng.integers(1, 4))
            image = np.ascontiguousarray(np.rot90(image, k=k))
            mask = np.ascontiguousarray(np.rot90(mask, k=k))

        if self.brightness_jitter > 0:
            alpha = float(
                self.rng.uniform(1.0 - self.brightness_jitter, 1.0 + self.brightness_jitter)
            )
            beta = float(self.rng.uniform(-12.0, 12.0))
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(
                np.uint8
            )

        return image, mask
