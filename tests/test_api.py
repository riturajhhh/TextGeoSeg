"""Integration tests for TextGeoSeg FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import backend.app as backend_app
from backend.db import GeoSegDatabase


def test_backend_upload_segment_export_and_history(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend_app, "db", GeoSegDatabase(tmp_path / "test.db"))
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(backend_app, "EXPORT_DIR", tmp_path / "exports")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "exports").mkdir(parents=True, exist_ok=True)

    client = TestClient(backend_app.app)

    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    h_json = h_res.json()
    assert h_json["status"] == "ok"

    # Upload synthetic RGB PNG
    buf = io.BytesIO()
    arr = np.random.randint(0, 255, size=(128, 128, 3), dtype=np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)

    up_res = client.post(
        "/api/upload",
        files={"file": ("test_tile.png", buf.getvalue(), "image/png")},
    )
    assert up_res.status_code == 200
    up_json = up_res.json()
    assert up_json["width"] == 128
    assert up_json["height"] == 128
    image_id = up_json["image_id"]

    # Run multi-query segmentation
    seg_res = client.post(
        "/api/segment",
        json={
            "image_id": image_id,
            "queries": ["building along the road", "paved road"],
            "threshold": 0.45,
            "opacity": 0.5,
            "refine_mask": True,
        },
    )
    assert seg_res.status_code == 200
    seg_json = seg_res.json()
    assert len(seg_json["results"]) == 2
    job_id = seg_json["results"][0]["job_id"]

    # Export PNG, GeoTIFF, and GeoJSON
    for fmt in ("png", "geotiff", "geojson"):
        exp_res = client.get(f"/api/export/{job_id}?fmt={fmt}")
        assert exp_res.status_code == 200
        assert len(exp_res.content) > 0

    # Verify SQLite query history recorded
    hist_res = client.get("/api/history?limit=10")
    assert hist_res.status_code == 200
    hist = hist_res.json()
    assert any(item["job_id"] == job_id for item in hist)


def test_backend_model_selection_and_sar_gating(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(backend_app, "db", GeoSegDatabase(tmp_path / "test2.db"))
    monkeypatch.setattr(backend_app, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(backend_app, "EXPORT_DIR", tmp_path / "exports")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "exports").mkdir(parents=True, exist_ok=True)

    client = TestClient(backend_app.app)
    m_res = client.get("/api/models")
    assert m_res.status_code == 200
    models = {m["key"]: m for m in m_res.json()}
    assert "v4" in models and "multi_sensor" in models
    assert models["v4"]["supports_sar"] is False

    # Upload RGB PNG and verify SAR mode is rejected when using v4 optical-only model
    buf = io.BytesIO()
    arr = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    up_res = client.post("/api/upload", files={"file": ("rgb.png", buf.getvalue(), "image/png")})
    assert up_res.status_code == 200
    img_id = up_res.json()["image_id"]

    seg_res = client.post(
        "/api/segment",
        json={
            "image_id": img_id,
            "queries": ["river"],
            "model_variant": "v4",
            "sensor_mode": "sar",
        },
    )
    assert seg_res.status_code == 400
    assert "SAR inference is disabled" in seg_res.json()["detail"]
