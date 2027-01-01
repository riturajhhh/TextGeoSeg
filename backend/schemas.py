"""Pydantic schemas for the TextGeoSeg FastAPI backend."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

ModelVariant = Literal["v4", "spatial_spectral", "global_local", "multi_sensor"]
SensorMode = Literal["optical", "multispectral", "sar", "optical_sar"]


class ModelInfo(BaseModel):
    key: ModelVariant
    label: str
    checkpoint_path: Optional[str] = None
    available: bool
    supports_multispectral: bool
    supports_global_local: bool
    supports_sar: bool
    num_parameters: Optional[int] = None


class UploadResponse(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    channels: int
    is_georeferenced: bool
    crs: Optional[str] = None
    sensor_type: str = "optical"
    has_multispectral: bool = False
    preview_base64: str
    global_preview_base64: str = ""


class SegmentRequest(BaseModel):
    image_id: str
    queries: List[str] = Field(..., min_length=1)
    model_variant: Optional[ModelVariant] = None
    sensor_mode: SensorMode = "optical"
    sar_image_id: Optional[str] = None
    sensor_metadata: Optional[Dict[str, str]] = None
    threshold: float = Field(0.5, ge=0.05, le=0.95)
    opacity: float = Field(0.45, ge=0.0, le=1.0)
    refine_mask: bool = True
    prompt_ensemble: bool = True
    flip_tta: bool = False


class QueryMaskResult(BaseModel):
    job_id: str
    query: str
    color_rgb: List[int]
    confidence_score: float
    segmented_area_ratio: float
    segmented_pixels: int
    total_pixels: int
    inference_time_ms: float
    num_tiles: int
    overlap_disagreement: float = 0.0
    alpha_optical: Optional[float] = None
    alpha_sar: Optional[float] = None
    mask_base64: str
    overlay_base64: str
    confidence_map_base64: str = ""


class SegmentResponse(BaseModel):
    image_id: str
    model_variant: str
    sensor_mode: str
    width: int
    height: int
    is_georeferenced: bool
    combined_overlay_base64: str
    total_inference_time_ms: float
    results: List[QueryMaskResult]
