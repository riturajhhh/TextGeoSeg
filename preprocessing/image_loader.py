"""Preprocessing utilities for loading PNG, JPG, TIFF, and GeoTIFF satellite imagery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

try:
    import rasterio
    from rasterio.transform import Affine

    HAS_RASTERIO = True
except ImportError:
    rasterio = None  # type: ignore[assignment]
    Affine = Any  # type: ignore[misc,assignment]
    HAS_RASTERIO = False


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class LoadedGeoImage:
    """Container for an image array and optional geospatial metadata."""

    image: np.ndarray  # H x W x C uint8 RGB
    width: int
    height: int
    channels: int
    crs: Optional[Any] = None
    transform: Optional[Any] = None
    is_georeferenced: bool = False


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Normalize arbitrary numeric raster arrays into HxWx3 uint8 RGB."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]

    if arr.dtype == np.uint8:
        return arr

    arr_f = arr.astype(np.float32)
    # Robust 2-98 percentile stretch for 16-bit / float satellite rasters
    lo, hi = np.percentile(arr_f, (2.0, 98.0))
    if hi - lo < 1e-6:
        return np.zeros_like(arr_f, dtype=np.uint8)
    scaled = np.clip((arr_f - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def load_satellite_image(path: str | Path) -> LoadedGeoImage:
    """Load PNG, JPG, TIFF, or GeoTIFF imagery, preserving georeferencing if rasterio is available."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".tif", ".tiff"} and HAS_RASTERIO:
        with rasterio.open(file_path) as src:
            count = src.count
            band_indices = [1, 2, 3] if count >= 3 else [1]
            data = src.read(band_indices)  # (C, H, W)
            hwc = np.transpose(data, (1, 2, 0))
            rgb = _to_uint8_rgb(hwc)
            return LoadedGeoImage(
                image=rgb,
                width=src.width,
                height=src.height,
                channels=rgb.shape[2],
                crs=src.crs,
                transform=src.transform,
                is_georeferenced=src.crs is not None,
            )

    with Image.open(file_path) as img:
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w, c = rgb.shape
    return LoadedGeoImage(
        image=rgb,
        width=w,
        height=h,
        channels=c,
        crs=None,
        transform=None,
        is_georeferenced=False,
    )


def image_to_tensor(
    image: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB image to normalized (3, H, W) float32 tensor."""
    if size is not None and (image.shape[0], image.shape[1]) != size:
        image = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    arr = image.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy()).float()


def save_geotiff_mask(
    mask: np.ndarray,
    output_path: str | Path,
    crs: Optional[Any] = None,
    transform: Optional[Any] = None,
) -> Path:
    """Save a binary/probability mask as GeoTIFF (if rasterio is installed) or TIFF."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = (mask > 0).astype(np.uint8) * 255 if mask.max() <= 1 else mask.astype(np.uint8)

    if HAS_RASTERIO:
        h, w = mask_u8.shape[:2]
        profile = {
            "driver": "GTiff",
            "height": h,
            "width": w,
            "count": 1,
            "dtype": "uint8",
            "compress": "lzw",
        }
        if crs is not None and transform is not None:
            profile["crs"] = crs
            profile["transform"] = transform
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(mask_u8, 1)
    else:
        Image.fromarray(mask_u8).save(out)
    return out
