"""FastAPI application for TextGeoSeg multi-modal inference and geospatial export."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
import rasterio
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from adaptation.prompt_bank import (
    REGISTER_TEMPLATES,
    encode_prompt_bank,
    ensemble_text_features,
)
from backend.db import GeoSegDatabase
from backend.schemas import (
    ModelInfo,
    ModelVariant,
    QueryMaskResult,
    SegmentRequest,
    SegmentResponse,
    UploadResponse,
)
from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.sar_dataset import SARTripletDataset
from inference.mask_refinement import refine_segmentation_mask
from inference.predict import predict_large_image
from inference.tiled_inference import run_global_local_tiled_inference
from inference.visualization import create_mask_overlay, mask_to_geojson
from models.textgeoseg import TextGeoSeg
from preprocessing.image_loader import (
    LoadedGeoImage,
    image_to_tensor,
    load_satellite_image,
    save_geotiff_mask,
)

UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
EXPORT_DIR = ROOT_DIR / "data" / "exports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

QUERY_PALETTE: List[Tuple[int, int, int]] = [
    (0, 220, 160),
    (56, 189, 248),
    (251, 191, 36),
    (244, 114, 182),
    (167, 139, 250),
    (248, 113, 113),
]

MODEL_SPECS: Dict[ModelVariant, Dict[str, Any]] = {
    "v4": {
        "label": "TextGeoSeg v4 Baseline",
        "candidates": [
            ROOT_DIR / "checkpoints" / "archive_v4_baseline" / "best.pt",
            ROOT_DIR / "checkpoints" / "textgeoseg_v4_roads" / "best.pt",
        ],
    },
    "spatial_spectral": {
        "label": "TextGeoSeg Spatial-Spectral (Contribution A)",
        "candidates": [
            ROOT_DIR / "checkpoints" / "textgeoseg_spatial_spectral" / "best.pt",
        ],
    },
    "global_local": {
        "label": "TextGeoSeg Global-Local (Contribution C)",
        "candidates": [
            ROOT_DIR / "checkpoints" / "textgeoseg_global_local" / "best.pt",
            ROOT_DIR / "checkpoints" / "textgeoseg_ac" / "best.pt",
        ],
    },
    "multi_sensor": {
        "label": "TextGeoSeg Unified Multi-Sensor (A+B+C)",
        "candidates": [
            ROOT_DIR / "checkpoints" / "textgeoseg_edge_prompt" / "best.pt",
            ROOT_DIR / "checkpoints" / "textgeoseg_unified" / "best.pt",
            ROOT_DIR / "checkpoints" / "tta_unified" / "last.pt",
            ROOT_DIR / "checkpoints" / "textgeoseg_optical_sar" / "best.pt",
        ],
    },
}

app = FastAPI(title="TextGeoSeg API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = GeoSegDatabase(ROOT_DIR / "data" / "textgeoseg.db")

_MODEL_STATE: Dict[str, Any] = {
    "model": None,
    "config": None,
    "checkpoint_path": None,
    "variant": None,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}
_LOADED_VARIANTS: Dict[str, Tuple[TextGeoSeg, Dict[str, Any], Optional[str]]] = {}
_IMAGE_CACHE: Dict[str, LoadedGeoImage] = {}
_MULTISPECTRAL_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
_SAR_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
_PROB_CACHE: Dict[Tuple[str, str, str, str, str], Tuple[np.ndarray, int, float, Optional[float], Optional[float]]] = {}
_JOB_CACHE: Dict[str, Dict[str, Any]] = {}


def _encode_png_base64(arr_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_global_preview_base64(arr_uint8: np.ndarray, max_dim: int = 256) -> str:
    h, w = arr_uint8.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(
            arr_uint8,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = arr_uint8
    return _encode_png_base64(resized)


def _encode_confidence_heatmap(prob_map: np.ndarray) -> str:
    u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _encode_png_base64(rgb)


def _render_sar_preview(sar_hw2: np.ndarray) -> np.ndarray:
    """Create a false-color visualization from VV/VH SAR channels using log backscatter."""
    vv = np.log1p(np.abs(sar_hw2[:, :, 0].astype(np.float32)))
    vh = np.log1p(np.abs(sar_hw2[:, :, min(1, sar_hw2.shape[2] - 1)].astype(np.float32)))

    def _norm(x: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(x, [2.0, 98.0])
        if hi - lo < 1e-5:
            return np.zeros_like(x, dtype=np.uint8)
        return np.clip((x - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    r = _norm(vv)
    g = _norm(vh)
    b = _norm(0.5 * (vv + vh))
    return np.stack([r, g, b], axis=-1)


def _resolve_variant_checkpoint(variant: ModelVariant) -> Optional[Path]:
    spec = MODEL_SPECS.get(variant)
    if spec is None:
        return None
    for p in spec["candidates"]:
        if p.exists():
            return p
    return None


def _default_variant() -> ModelVariant:
    for v in ("multi_sensor", "global_local", "spatial_spectral", "v4"):
        if _resolve_variant_checkpoint(v) is not None:  # type: ignore[arg-type]
            return v  # type: ignore[return-value]
    return "v4"


def _load_variant_model(variant: Optional[ModelVariant] = None) -> Tuple[TextGeoSeg, Dict[str, Any], Optional[str], str]:
    device = _MODEL_STATE["device"]
    env_ckpt = os.environ.get("TEXTGEOSEG_CHECKPOINT")
    if env_ckpt and Path(env_ckpt).exists() and variant is None:
        key = "__env__"
        if key not in _LOADED_VARIANTS:
            ckpt = torch.load(env_ckpt, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or yaml.safe_load((ROOT_DIR / "configs" / "baseline_v4.yaml").read_text(encoding="utf-8"))
            model = TextGeoSeg.from_config(cfg).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            _LOADED_VARIANTS[key] = (model, cfg, env_ckpt)
        m, c, cp = _LOADED_VARIANTS[key]
        return m, c, cp, key

    target_variant: ModelVariant = variant or _default_variant()
    if target_variant in _LOADED_VARIANTS:
        m, c, cp = _LOADED_VARIANTS[target_variant]
        return m, c, cp, target_variant

    ckpt_path = _resolve_variant_checkpoint(target_variant)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config")
        if cfg is None:
            cfg = yaml.safe_load((ROOT_DIR / "configs" / "baseline_v4.yaml").read_text(encoding="utf-8"))
        model = TextGeoSeg.from_config(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _LOADED_VARIANTS[target_variant] = (model, cfg, str(ckpt_path))
        return model, cfg, str(ckpt_path), target_variant

    if variant is not None and variant != "v4":
        raise HTTPException(
            status_code=400,
            detail=f"Checkpoint for model '{variant}' is not trained or missing on disk.",
        )

    cfg_file = ROOT_DIR / "configs" / "refsegrs.yaml"
    if not cfg_file.exists():
        cfg_file = ROOT_DIR / "configs" / "baseline.yaml"
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    model = TextGeoSeg.from_config(cfg).to(device)
    model.eval()
    _LOADED_VARIANTS[target_variant] = (model, cfg, None)
    return model, cfg, None, target_variant


def load_active_model(variant: Optional[ModelVariant] = None) -> TextGeoSeg:
    """Lazy-load TextGeoSeg model from checkpoint or requested variant."""
    if variant is None and _MODEL_STATE["model"] is not None:
        return _MODEL_STATE["model"]
    model, cfg, ckpt_path, used_key = _load_variant_model(variant)
    _MODEL_STATE["model"] = model
    _MODEL_STATE["config"] = cfg
    _MODEL_STATE["checkpoint_path"] = ckpt_path
    _MODEL_STATE["variant"] = used_key
    return model


def _get_loaded_image(image_id: str) -> LoadedGeoImage:
    if image_id in _IMAGE_CACHE:
        return _IMAGE_CACHE[image_id]
    meta = db.get_image(image_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Image '{image_id}' not found.")
    loaded = load_satellite_image(meta["file_path"])
    _IMAGE_CACHE[image_id] = loaded
    return loaded


def _try_inspect_geotiff_extra(path: Path, modality: str) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[Tuple[np.ndarray, np.ndarray]], Optional[LoadedGeoImage]]:
    """Inspect GeoTIFF for 6-band Sentinel-2 optical or 1/2-band Sentinel-1 SAR payloads."""
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None, None, None
    with rasterio.open(path) as src:
        count = src.count
        crs = src.crs
        transform = src.transform
        h, w = src.height, src.width

    if modality == "sar":
        if count not in (1, 2):
            raise HTTPException(
                status_code=400,
                detail=f"SAR mode requires 1 (VV) or 2 (VV/VH) GeoTIFF bands, got {count}.",
            )
        sar_arr, sar_mask = SARTripletDataset.load_sar_array(path)
        preview = _render_sar_preview(sar_arr)
        loaded = LoadedGeoImage(
            image=preview,
            width=w,
            height=h,
            channels=count,
            crs=crs,
            transform=transform,
            is_georeferenced=crs is not None,
        )
        return None, (sar_arr, sar_mask), loaded

    if count >= 6:
        rgb_u8, extra_bands = MultispectralTripletDataset._load_6band_s2(path)
        loaded = LoadedGeoImage(
            image=rgb_u8,
            width=w,
            height=h,
            channels=count,
            crs=crs,
            transform=transform,
            is_georeferenced=crs is not None,
        )
        return (rgb_u8, extra_bands), None, loaded
    return None, None, None


@app.get("/api/health")
def health() -> Dict[str, Any]:
    model = load_active_model()
    cfg = _MODEL_STATE["config"] or {}
    mcfg = cfg.get("model", {})
    return {
        "status": "ok",
        "device": str(_MODEL_STATE["device"]),
        "active_variant": _MODEL_STATE["variant"],
        "checkpoint": _MODEL_STATE["checkpoint_path"],
        "backbone": mcfg.get("image_encoder", {}).get("backbone", "resnet34"),
        "fusion_strategy": mcfg.get("fusion", {}).get("strategy", "hybrid"),
        "text_encoder": mcfg.get("text_encoder", {}).get("model_name", "all-MiniLM-L6-v2"),
        "supports_multispectral": bool(getattr(model, "use_spatial_spectral", False)),
        "supports_global_local": bool(getattr(model, "use_global_local", False)),
        "supports_sar": bool(getattr(model, "use_sensor_adaptation", False)),
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }


@app.get("/api/models", response_model=List[ModelInfo])
def list_models() -> List[ModelInfo]:
    """List available model architectures and verified sensor capabilities."""
    out: List[ModelInfo] = []
    for key, spec in MODEL_SPECS.items():
        ckpt_path = _resolve_variant_checkpoint(key)
        supports_ms = key in ("spatial_spectral", "multi_sensor")
        supports_gl = key in ("global_local", "multi_sensor")
        supports_sar = key == "multi_sensor"
        num_params: Optional[int] = None
        if ckpt_path is not None:
            try:
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                cfg = ckpt.get("config", {})
                mcfg = cfg.get("model", cfg)
                supports_ms = bool(mcfg.get("spatial_spectral", {}).get("enabled", False))
                supports_gl = bool(mcfg.get("global_context", {}).get("enabled", False))
                supports_sar = bool(mcfg.get("sensor_adaptation", {}).get("enabled", False))
                num_params = sum(int(t.numel()) for t in ckpt["model_state_dict"].values())
            except Exception:
                pass
        out.append(
            ModelInfo(
                key=key,
                label=spec["label"],
                checkpoint_path=str(ckpt_path) if ckpt_path else None,
                available=ckpt_path is not None,
                supports_multispectral=supports_ms,
                supports_global_local=supports_gl,
                supports_sar=supports_sar,
                num_parameters=num_params,
            )
        )
    return out


@app.post("/api/select-model")
def select_model(variant: ModelVariant = Query(...)) -> Dict[str, Any]:
    model = load_active_model(variant)
    return {
        "selected": variant,
        "checkpoint": _MODEL_STATE["checkpoint_path"],
        "supports_multispectral": bool(getattr(model, "use_spatial_spectral", False)),
        "supports_global_local": bool(getattr(model, "use_global_local", False)),
        "supports_sar": bool(getattr(model, "use_sensor_adaptation", False)),
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }


@app.post("/api/reload")
def reload_model() -> Dict[str, Any]:
    _MODEL_STATE["model"] = None
    _LOADED_VARIANTS.clear()
    _PROB_CACHE.clear()
    load_active_model()
    return {"reloaded": True, "checkpoint": _MODEL_STATE["checkpoint_path"]}


@app.post("/api/upload", response_model=UploadResponse)
async def upload_image(
    file: UploadFile = File(...),
    modality: str = Query("optical", pattern="^(optical|multispectral|sar)$"),
) -> UploadResponse:
    suffix = Path(file.filename or "image.png").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Please upload PNG, JPG, TIFF, or GeoTIFF.",
        )
    if modality == "sar" and suffix not in {".tif", ".tiff"}:
        raise HTTPException(
            status_code=400,
            detail="SAR imagery must be uploaded as 1-band (VV) or 2-band (VV/VH) GeoTIFF (.tif/.tiff).",
        )

    image_id = uuid.uuid4().hex[:12]
    save_path = UPLOAD_DIR / f"{image_id}{suffix}"
    content = await file.read()
    save_path.write_bytes(content)

    ms_data, sar_data, geo_loaded = _try_inspect_geotiff_extra(save_path, modality)
    loaded = geo_loaded if geo_loaded is not None else load_satellite_image(save_path)
    _IMAGE_CACHE[image_id] = loaded
    if ms_data is not None:
        _MULTISPECTRAL_CACHE[image_id] = ms_data
    if sar_data is not None:
        _SAR_CACHE[image_id] = sar_data

    crs_str = str(loaded.crs) if loaded.crs is not None else None
    db.insert_image(
        image_id=image_id,
        filename=file.filename or save_path.name,
        file_path=str(save_path),
        width=loaded.width,
        height=loaded.height,
        channels=loaded.channels,
        is_georeferenced=loaded.is_georeferenced,
        crs=crs_str,
    )

    return UploadResponse(
        image_id=image_id,
        filename=file.filename or save_path.name,
        width=loaded.width,
        height=loaded.height,
        channels=loaded.channels,
        is_georeferenced=loaded.is_georeferenced,
        crs=crs_str,
        sensor_type=modality if sar_data is not None else ("multispectral" if ms_data is not None else "optical"),
        has_multispectral=ms_data is not None,
        preview_base64=_encode_png_base64(loaded.image),
        global_preview_base64=_make_global_preview_base64(loaded.image),
    )


@app.get("/api/samples")
def list_sample_images() -> List[Dict[str, str]]:
    """List RefSegRS test samples plus Sentinel-1/Sentinel-2 paired validation samples if available."""
    samples: List[Dict[str, str]] = []
    seen = set()

    s1s2_manifest = ROOT_DIR / "data" / "s1s2_paired_manifest.jsonl"
    if s1s2_manifest.exists():
        with s1s2_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if item.get("split") != "val":
                    continue
                p = Path(item.get("spectral_path") or item["image_path"])
                sar_p = Path(item["sar_path"]) if item.get("sar_path") else None
                if not p.exists() or p.name in seen:
                    continue
                seen.add(p.name)
                samples.append(
                    {
                        "name": f"S1+S2: {p.name}",
                        "path": str(p),
                        "sar_path": str(sar_p) if (sar_p and sar_p.exists()) else "",
                        "sensor": "optical_sar",
                        "suggested_query": item.get("query", "Segment all rivers and water bodies."),
                    }
                )
                if len(samples) >= 3:
                    break

    manifest = ROOT_DIR / "data" / "refsegrs_manifest.jsonl"
    if manifest.exists():
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                if item.get("split") != "test":
                    continue
                p = Path(item["image_path"])
                if not p.exists() or p.name in seen:
                    continue
                seen.add(p.name)
                samples.append(
                    {
                        "name": p.name,
                        "path": str(p),
                        "sar_path": "",
                        "sensor": "optical",
                        "suggested_query": item.get("query", ""),
                    }
                )
                if len(samples) >= 8:
                    break
    return samples


@app.post("/api/load-sample", response_model=UploadResponse)
def load_sample_image(
    sample_path: str = Query(...),
    sar_path: str = Query(""),
) -> UploadResponse:
    p = Path(sample_path).resolve()
    data_root = (ROOT_DIR / "data").resolve()
    if data_root not in p.parents or not p.exists():
        raise HTTPException(status_code=400, detail="Invalid sample path.")

    ms_data, _, geo_loaded = _try_inspect_geotiff_extra(p, "multispectral" if p.suffix.lower() in {".tif", ".tiff"} else "optical")
    loaded = geo_loaded if geo_loaded is not None else load_satellite_image(p)
    image_id = f"smp_{uuid.uuid4().hex[:8]}"
    _IMAGE_CACHE[image_id] = loaded
    if ms_data is not None:
        _MULTISPECTRAL_CACHE[image_id] = ms_data

    if sar_path:
        sp = Path(sar_path).resolve()
        if data_root in sp.parents and sp.exists():
            _, sar_data, _ = _try_inspect_geotiff_extra(sp, "sar")
            if sar_data is not None:
                _SAR_CACHE[image_id] = sar_data

    crs_str = str(loaded.crs) if loaded.crs is not None else None
    db.insert_image(
        image_id=image_id,
        filename=p.name,
        file_path=str(p),
        width=loaded.width,
        height=loaded.height,
        channels=loaded.channels,
        is_georeferenced=loaded.is_georeferenced,
        crs=crs_str,
    )
    return UploadResponse(
        image_id=image_id,
        filename=p.name,
        width=loaded.width,
        height=loaded.height,
        channels=loaded.channels,
        is_georeferenced=loaded.is_georeferenced,
        crs=crs_str,
        sensor_type="multispectral" if ms_data is not None else "optical",
        has_multispectral=ms_data is not None,
        preview_base64=_encode_png_base64(loaded.image),
        global_preview_base64=_make_global_preview_base64(loaded.image),
    )


def _run_multimodal_inference(
    model: TextGeoSeg,
    loaded: LoadedGeoImage,
    query: str,
    sensor_mode: str,
    ms_pair: Optional[Tuple[np.ndarray, np.ndarray]],
    sar_pair: Optional[Tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    tile_size: int = 256,
    overlap: int = 64,
    use_prompt_ensemble: bool = True,
) -> Tuple[np.ndarray, int, float, Optional[float], Optional[float]]:
    """Run native-resolution tiled inference for multispectral, SAR-only, or paired Optical+SAR inputs."""
    from inference.tiled_inference import _tile_starts
    from models.global_context.overlap_consistency import confidence_weighted_tile_window
    from models.text_encoder import TextFeatures

    orig_h, orig_w = loaded.height, loaded.width
    use_opt = sensor_mode != "sar"
    use_sar = sensor_mode in ("sar", "optical_sar")

    pad_h = max(0, tile_size - orig_h)
    pad_w = max(0, tile_size - orig_w)
    img_pad = (
        np.pad(loaded.image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        if (pad_h > 0 or pad_w > 0)
        else loaded.image
    )
    h, w = img_pad.shape[:2]

    extra_pad = None
    if use_opt and getattr(model, "use_spatial_spectral", False) and ms_pair is not None:
        extra_arr = ms_pair[1]
        if extra_arr.shape[:2] != (orig_h, orig_w):
            extra_arr = cv2.resize(extra_arr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        extra_pad = (
            np.pad(extra_arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            if (pad_h > 0 or pad_w > 0)
            else extra_arr
        )

    sar_pad = None
    sar_mask_np = None
    if use_sar and sar_pair is not None:
        sar_arr, smask = sar_pair
        if sar_arr.shape[:2] != (orig_h, orig_w):
            sar_arr = cv2.resize(sar_arr, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        sar_pad = (
            np.pad(sar_arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            if (pad_h > 0 or pad_w > 0)
            else sar_arr
        )
        sar_mask_np = smask

    ys = _tile_starts(h, tile_size, overlap)
    xs = _tile_starts(w, tile_size, overlap)
    coords = [(y, x) for y in ys for x in xs]

    base_text = (
        ensemble_text_features(
            encode_prompt_bank(model, [query], device=device, templates=REGISTER_TEMPLATES)
        )
        if use_prompt_ensemble
        else model.encode_text([query], device=device)
    )
    global_ctx = None
    if use_opt and getattr(model, "use_global_local", False):
        g_tensor = image_to_tensor(loaded.image, size=(256, 256)).unsqueeze(0).to(device)
        global_ctx = model.encode_global_context(g_tensor)

    prob_acc = np.zeros((h, w), dtype=np.float32)
    prob_sq_acc = np.zeros((h, w), dtype=np.float32)
    weight_acc = np.zeros((h, w), dtype=np.float32)
    count_acc = np.zeros((h, w), dtype=np.float32)
    base_win = confidence_weighted_tile_window(tile_size, edge_suppression_power=1.5)
    alpha_o_list: List[float] = []
    alpha_s_list: List[float] = []

    with torch.no_grad():
        for y, x in coords:
            tile_rgb = img_pad[y : y + tile_size, x : x + tile_size]
            opt_tensor = image_to_tensor(tile_rgb).unsqueeze(0).to(device) if use_opt else None
            rgb_01 = (
                torch.from_numpy(np.transpose(tile_rgb.astype(np.float32) / 255.0, (2, 0, 1)).copy())
                .unsqueeze(0)
                .to(device)
                if use_opt
                else None
            )
            extra_tensor = (
                torch.from_numpy(
                    np.transpose(extra_pad[y : y + tile_size, x : x + tile_size], (2, 0, 1)).copy()
                )
                .unsqueeze(0)
                .to(device)
                if extra_pad is not None
                else None
            )
            band_mask = (
                torch.ones((1, extra_tensor.shape[1]), device=device, dtype=torch.float32)
                if extra_tensor is not None
                else None
            )
            sar_tensor = (
                torch.from_numpy(
                    np.transpose(sar_pad[y : y + tile_size, x : x + tile_size], (2, 0, 1)).copy()
                )
                .unsqueeze(0)
                .to(device)
                if sar_pad is not None
                else None
            )
            sar_mask_t = (
                torch.from_numpy(sar_mask_np.copy()).unsqueeze(0).to(device)
                if sar_mask_np is not None
                else None
            )
            tile_boxes = (
                torch.tensor(
                    [[y / max(1, h), x / max(1, w), (y + tile_size) / max(1, h), (x + tile_size) / max(1, w)]],
                    device=device,
                    dtype=torch.float32,
                )
                if global_ctx is not None
                else None
            )
            tiled_text = TextFeatures(
                token_embeddings=base_text.token_embeddings,
                attention_mask=base_text.attention_mask,
                sentence_embedding=base_text.sentence_embedding,
            )
            out = model.forward_with_text_features(
                images=opt_tensor,
                text_feats=tiled_text,
                rgb_01=rgb_01,
                extra_bands=extra_tensor,
                band_mask=band_mask,
                global_ctx=global_ctx,
                tile_coords=tile_boxes,
                sar=sar_tensor,
                sar_band_mask=sar_mask_t,
                has_optical=torch.tensor([1.0 if use_opt else 0.0], device=device),
                has_sar=torch.tensor([1.0 if use_sar else 0.0], device=device),
            )
            if out.modality_weights is not None:
                alpha_o_list.append(float(out.modality_weights[0].mean().item()))
                alpha_s_list.append(float(out.modality_weights[1].mean().item()))
            tp = out.probs.squeeze().cpu().numpy().astype(np.float32)
            conf_w = 0.5 + np.abs(tp - 0.5)
            w_map = base_win * conf_w
            prob_acc[y : y + tile_size, x : x + tile_size] += tp * w_map
            prob_sq_acc[y : y + tile_size, x : x + tile_size] += (tp * tp) * w_map
            weight_acc[y : y + tile_size, x : x + tile_size] += w_map
            count_acc[y : y + tile_size, x : x + tile_size] += 1.0

    merged = prob_acc / np.maximum(weight_acc, 1e-6)
    mean_sq = prob_sq_acc / np.maximum(weight_acc, 1e-6)
    ov_mask = count_acc[:orig_h, :orig_w] > 1.5
    overlap_disagree = (
        float(np.sqrt(np.maximum(0.0, mean_sq[:orig_h, :orig_w] - merged[:orig_h, :orig_w] ** 2))[ov_mask].mean())
        if ov_mask.any()
        else 0.0
    )
    a_opt = float(np.mean(alpha_o_list)) if alpha_o_list else None
    a_sar = float(np.mean(alpha_s_list)) if alpha_s_list else None
    return merged[:orig_h, :orig_w].astype(np.float32), len(coords), overlap_disagree, a_opt, a_sar


@app.post("/api/segment", response_model=SegmentResponse)
def run_segmentation(req: SegmentRequest) -> SegmentResponse:
    model = load_active_model(req.model_variant)
    active_variant = str(_MODEL_STATE["variant"] or req.model_variant or "v4")
    loaded = _get_loaded_image(req.image_id)
    cfg = _MODEL_STATE["config"] or {}
    icfg = cfg.get("inference", {})
    tile_size = int(icfg.get("tile_size", 256))
    overlap = int(icfg.get("tile_overlap", 64))
    batch_size = int(icfg.get("batch_size", 8))

    if req.sensor_mode in ("sar", "optical_sar") and not getattr(model, "use_sensor_adaptation", False):
        raise HTTPException(
            status_code=400,
            detail="SAR inference is disabled for the selected optical-only model. Select TextGeoSeg Multi-Sensor.",
        )
    if req.sensor_mode == "multispectral" and not getattr(model, "use_spatial_spectral", False):
        raise HTTPException(
            status_code=400,
            detail="Multispectral mode requires a Spatial-Spectral or Unified Multi-Sensor model.",
        )

    sar_pair = _SAR_CACHE.get(req.sar_image_id) if req.sar_image_id else _SAR_CACHE.get(req.image_id)
    if req.sensor_mode in ("sar", "optical_sar") and sar_pair is None:
        raise HTTPException(
            status_code=400,
            detail=f"Sensor mode '{req.sensor_mode}' requires a paired Sentinel-1 SAR GeoTIFF upload or S1+S2 sample.",
        )

    ms_pair = _MULTISPECTRAL_CACHE.get(req.image_id)
    if req.sensor_mode == "multispectral" and ms_pair is None:
        raise HTTPException(
            status_code=400,
            detail="Multispectral mode requires a 6-band Sentinel-2 GeoTIFF upload or S2 sample.",
        )

    t_total_0 = time.perf_counter()
    combined_vis = loaded.image.copy()
    results: List[QueryMaskResult] = []
    total_pixels = max(1, loaded.width * loaded.height)

    for idx, raw_q in enumerate(req.queries):
        q = raw_q.strip()
        if not q:
            continue
        color = QUERY_PALETTE[idx % len(QUERY_PALETTE)]
        sar_key = req.sar_image_id or ("embedded" if sar_pair is not None else "none")
        cache_key = (
            req.image_id,
            q,
            active_variant,
            req.sensor_mode,
            f"{sar_key}|pe={int(req.prompt_ensemble)}|ft={int(req.flip_tta)}",
        )

        t0 = time.perf_counter()
        if cache_key in _PROB_CACHE:
            prob_map, num_tiles, overlap_disagree, a_opt, a_sar = _PROB_CACHE[cache_key]
        else:
            if req.sensor_mode == "optical":
                if getattr(model, "use_global_local", False):
                    pred = run_global_local_tiled_inference(
                        model=model,
                        image_rgb=loaded.image,
                        query=q,
                        device=_MODEL_STATE["device"],
                        tile_size=tile_size,
                        overlap=overlap,
                        batch_size=batch_size,
                        threshold=req.threshold,
                        refine_mask=req.refine_mask,
                        use_prompt_ensemble=req.prompt_ensemble,
                        use_flip_tta=req.flip_tta,
                    )
                    prob_map = pred.prob_map
                    num_tiles = pred.num_tiles
                    overlap_disagree = pred.overlap_disagreement
                    a_opt, a_sar = (1.0, 0.0) if getattr(model, "use_sensor_adaptation", False) else (None, None)
                else:
                    pred = predict_large_image(
                        model=model,
                        image_rgb=loaded.image,
                        query=q,
                        device=_MODEL_STATE["device"],
                        tile_size=tile_size,
                        overlap=overlap,
                        batch_size=batch_size,
                        threshold=req.threshold,
                        refine_mask=req.refine_mask,
                        use_prompt_ensemble=req.prompt_ensemble,
                        use_flip_tta=req.flip_tta,
                    )
                    prob_map = pred.prob_map
                    num_tiles = pred.num_tiles
                    overlap_disagree = 0.0
                    a_opt, a_sar = (1.0, 0.0) if getattr(model, "use_sensor_adaptation", False) else (None, None)
            else:
                prob_map, num_tiles, overlap_disagree, a_opt, a_sar = _run_multimodal_inference(
                    model=model,
                    loaded=loaded,
                    query=q,
                    sensor_mode=req.sensor_mode,
                    ms_pair=ms_pair,
                    sar_pair=sar_pair,
                    device=_MODEL_STATE["device"],
                    tile_size=tile_size,
                    overlap=overlap,
                    use_prompt_ensemble=req.prompt_ensemble,
                )
            _PROB_CACHE[cache_key] = (prob_map, num_tiles, overlap_disagree, a_opt, a_sar)

        if req.refine_mask:
            binary_mask = refine_segmentation_mask(
                prob_map, loaded.image, threshold=req.threshold
            )
        else:
            binary_mask = (prob_map >= req.threshold).astype(np.uint8)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fg_pixels = int(binary_mask.sum())
        area_ratio = float(fg_pixels / total_pixels)
        conf = (
            float(prob_map[binary_mask == 1].mean())
            if fg_pixels > 0
            else float(1.0 - prob_map.mean())
        )

        overlay = create_mask_overlay(
            loaded.image, binary_mask, color=color, opacity=req.opacity, draw_contours=True
        )
        combined_vis = create_mask_overlay(
            combined_vis, binary_mask, color=color, opacity=req.opacity, draw_contours=True
        )

        job_id = uuid.uuid4().hex[:12]
        _JOB_CACHE[job_id] = {
            "image_id": req.image_id,
            "query": q,
            "binary_mask": binary_mask,
            "loaded": loaded,
        }
        db.insert_history(
            job_id=job_id,
            image_id=req.image_id,
            query=q,
            threshold=req.threshold,
            refine_mask=req.refine_mask,
            confidence_score=conf,
            segmented_area_ratio=area_ratio,
            segmented_pixels=fg_pixels,
            inference_time_ms=elapsed_ms,
        )

        mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
        results.append(
            QueryMaskResult(
                job_id=job_id,
                query=q,
                color_rgb=list(color),
                confidence_score=conf,
                segmented_area_ratio=area_ratio,
                segmented_pixels=fg_pixels,
                total_pixels=total_pixels,
                inference_time_ms=elapsed_ms,
                num_tiles=num_tiles,
                overlap_disagreement=overlap_disagree,
                alpha_optical=a_opt,
                alpha_sar=a_sar,
                mask_base64=_encode_png_base64(mask_u8),
                overlay_base64=_encode_png_base64(overlay),
                confidence_map_base64=_encode_confidence_heatmap(prob_map),
            )
        )

    if not results:
        raise HTTPException(status_code=400, detail="Provide at least one non-empty query.")

    return SegmentResponse(
        image_id=req.image_id,
        model_variant=active_variant,
        sensor_mode=req.sensor_mode,
        width=loaded.width,
        height=loaded.height,
        is_georeferenced=loaded.is_georeferenced,
        combined_overlay_base64=_encode_png_base64(combined_vis),
        total_inference_time_ms=(time.perf_counter() - t_total_0) * 1000.0,
        results=results,
    )


@app.get("/api/export/{job_id}")
def export_mask(
    job_id: str,
    fmt: str = Query("png", pattern="^(png|geotiff|geojson)$"),
) -> Response:
    job = _JOB_CACHE.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Segmentation job not found or expired.")

    binary_mask: np.ndarray = job["binary_mask"]
    loaded: LoadedGeoImage = job["loaded"]
    query_str: str = job["query"]

    if fmt == "png":
        buf = io.BytesIO()
        Image.fromarray((binary_mask > 0).astype(np.uint8) * 255).save(buf, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="mask_{job_id}.png"'},
        )

    if fmt == "geotiff":
        out_tif = EXPORT_DIR / f"mask_{job_id}.tif"
        save_geotiff_mask(
            binary_mask, out_tif, crs=loaded.crs, transform=loaded.transform
        )
        data = out_tif.read_bytes()
        return Response(
            content=data,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="mask_{job_id}.tif"'},
        )

    gj = mask_to_geojson(
        binary_mask, query=query_str, transform=loaded.transform, crs=loaded.crs
    )
    return Response(
        content=json.dumps(gj, indent=2),
        media_type="application/geo+json",
        headers={"Content-Disposition": f'attachment; filename="boundaries_{job_id}.geojson"'},
    )


@app.get("/api/history")
def get_history(limit: int = 30) -> List[Dict[str, Any]]:
    return db.list_history(limit=limit)


FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
