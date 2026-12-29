"""Overlay rendering and segmentation export visualization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def create_mask_overlay(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 220, 160),
    opacity: float = 0.45,
    draw_contours: bool = True,
) -> np.ndarray:
    """Overlay a binary segmentation mask with optional crisp contours onto RGB imagery."""
    overlay = image_rgb.astype(np.float32).copy()
    mask_bool = binary_mask > 0
    if mask_bool.any():
        color_arr = np.array(color, dtype=np.float32)
        overlay[mask_bool] = (
            (1.0 - opacity) * overlay[mask_bool] + opacity * color_arr
        )
    out = np.clip(overlay, 0, 255).astype(np.uint8)

    if draw_contours and mask_bool.any():
        contours, _ = cv2.findContours(
            (binary_mask > 0).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(out, contours, -1, color, thickness=2)

    return out


def save_png_mask(binary_mask: np.ndarray, output_path: str | Path) -> Path:
    """Save binary mask as a single-channel PNG (0/255)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((binary_mask > 0).astype(np.uint8) * 255).save(out)
    return out


def mask_to_geojson(
    binary_mask: np.ndarray,
    query: str = "",
    transform: Optional[Any] = None,
    crs: Optional[Any] = None,
    min_contour_area: float = 16.0,
    simplify_tol: float = 1.5,
) -> Dict[str, Any]:
    """Convert binary mask contours into a GeoJSON FeatureCollection.

    If a rasterio affine ``transform`` is provided, pixel coordinates (col, row)
    are projected into georeferenced map coordinates; otherwise pixel coordinates are used.
    """
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    features: List[Dict[str, Any]] = []
    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        if area < min_contour_area or len(cnt) < 3:
            continue
        approx = cv2.approxPolyDP(cnt, simplify_tol, closed=True)
        if len(approx) < 3:
            continue

        ring: List[List[float]] = []
        for pt in approx.reshape(-1, 2):
            col, row = float(pt[0]), float(pt[1])
            if transform is not None:
                x, y = transform @ (col, row)
                ring.append([float(x), float(y)])
            else:
                ring.append([col, row])
        if ring[0] != ring[-1]:
            ring.append(ring[0])

        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": idx,
                    "query": query,
                    "pixel_area": area,
                    "georeferenced": transform is not None,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        )

    geojson: Dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    if crs is not None:
        geojson["crs"] = {
            "type": "name",
            "properties": {"name": str(crs)},
        }
    return geojson


def save_geojson_mask(
    binary_mask: np.ndarray,
    output_path: str | Path,
    query: str = "",
    transform: Optional[Any] = None,
    crs: Optional[Any] = None,
) -> Path:
    """Export segmentation boundaries as a GeoJSON file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gj = mask_to_geojson(binary_mask, query=query, transform=transform, crs=crs)
    out.write_text(json.dumps(gj, indent=2), encoding="utf-8")
    return out

