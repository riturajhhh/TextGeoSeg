# TextGeoSeg – Context-Aware Spatial-Spectral & Multi-Sensor Text-Guided Geospatial Segmentation

**TextGeoSeg** is a modular vision-language dense pixel segmentation framework for satellite imagery. Given high-resolution optical RGB, multispectral Sentinel-2, and/or Sentinel-1 SAR radar imagery paired with natural-language queries (e.g., *"Segment cultivated agricultural fields"*, *"Highlight buildings surrounded by vegetation"*, *"Segment roads passing through forest regions"*), it predicts query-conditioned pixel-level segmentation masks with sharp boundaries and georeferenced GIS export.

---

## 1. Key Capabilities & Research Contributions

Building cleanly on the **TextGeoSeg `v4`** ResNet-34 + `all-MiniLM-L6-v2` hybrid fusion baseline (`46.25M` params), the **Unified Multi-Sensor (`A + B + C`)** model (`49.82M` params) adds three modular research extensions:

1. **Contribution A — Text-Conditioned Spatial-Spectral Decoding** (`models/spatial_spectral/`):
   - **`SpectralInputAdapter`**: Extracts Sentinel-2 `NIR (B8)` and `SWIR (B11, B12)` representations with valid-band `NDWI`, `MNDWI`, and `NDVI` computation (zero band fabrication when RGB-only).
   - **`TokenAwareSpatialAttention` & `TextPixelAlignmentHead`**: Word-level cross-attention and dense pixel-text similarity alignment at stride 8 / stride 4.
2. **Contribution B — Cross-Modal Optical–SAR Adaptation** (`models/sensor_adaptation/`):
   - **`SAREncoder`**: Log-dB radar normalization + speckle-robust dilated residual blocks supporting 1-band (`VV`) and 2-band (`VV/VH`) Sentinel-1 SAR.
   - **`CrossModalSensorAlignment` & `TextConditionedSensorFusion`**: InfoNCE geographic alignment + missing-modality-safe gated fusion (`Optical-only`, `SAR-only`, or `Optical + SAR`).
3. **Contribution C — Global-Local Context & Overlap Consistency** (`models/global_context/` & `inference/tiled_inference.py`):
   - **`GlobalSceneEncoder` + `LocalTileFeatureEnhancer` + `GlobalLocalContextFusion`**: Injects `8×8` macro scene context and tile coordinates `[y0, x0, y1, x1]` while preserving `1:1` native tile resolution and minimizing overlap seams (`OverlapConsistencyLoss`).
4. **Thin-Topology & Boundary Precision** (`training/losses.py`, `inference/mask_refinement.py`):
   - **`SoftClDiceLoss`** skeleton-topology supervision + Sobel/band **`BoundaryLoss`** + top-hat thin-ridge protection during RGB-guided edge snapping.

---

## 2. Verified Performance Summary

Evaluated on held-out multi-domain validation (`151` optical/multispectral scenes), paired multi-sensor validation (`175` scenes), `24` unseen Sentinel-1/Sentinel-2 tiles, `1024×1024` LoveDA tiled scenes, and the `1,817`-sample RefSegRS test split (full CSV/JSON reports in `evaluation/reports/`):

- **151-Sample Validation (`Unified v3` vs `v4` Baseline)**:
  - **Overall IoU**: `0.4279 →` **`0.4898`** (`+6.19 pts`) | **mIoU**: `0.6685 →` **`0.7094`**
  - **Dice / F1**: `0.5398 →` **`0.6022`** (`+6.24 pts`) | **Pixel Accuracy**: `92.41% →` **`94.30%`**
  - **Boundary F1**: `0.4568 →` **`0.5529`** (`+9.61 pts`) | **Boundary IoU**: `0.2947 →` **`0.3730`** (`+7.83 pts`)
  - **Per-Category IoU**: Water **`0.6932`**, Road **`0.5381`**, Building **`0.5101`**, Agriculture **`0.4763`**, Forest **`0.4736`**, Referring **`0.3418`**, Small Objects (`<5%` area) **`0.3163`** (`+7.23 pts`).
- **175-Sample Optical + Sentinel-1/2 Validation**: **IoU `0.5304`**, **Dice `0.6378`**, **Boundary F1 `0.5823`**.
- **24 Unseen Sentinel-1/2 Cross-Sensor Scenes**: Optical-only **`0.8065`** IoU | Optical+SAR **`0.7857`** IoU (`97.22%` precision) | SAR-only **`0.7145`** IoU (`0.8054` Dice).
- **Large `1024×1024` LoveDA Tiled Consistency**: `+5.98 pts` IoU and `48.8%` lower overlap seam disagreement at `256×256` tiles (`Unified` vs `v4`).
- **Automated Test Suite (`pytest -v`)**: **29 / 29 passed** (`0` failed, `0` skipped).

---

## 3. Project Structure

```
TextGeoSeg/
├── backend/                     # FastAPI server (model/sensor selection, SAR gating, SQLite, GeoTIFF/GeoJSON)
├── checkpoints/                 # Training curves & histories (.pt weights excluded from git via .gitignore)
├── configs/                     # YAML configs (baseline_v4, spatial_spectral, global_local, optical_sar, unified_*)
├── datasets/                    # RefSegRS, LoveDA, S2-Water, S1S2-Water preparers, paired loaders & validator
├── docs/                        # ARCHITECTURE.md, DATASETS.md, RESEARCH_REPORT.md
├── evaluation/                  # Ablation, cross-region, cross-sensor, boundary, small-object & tiled benchmarks
│   ├── reports/                 # Verified JSON & CSV evaluation tables
│   └── visuals/                 # 5-panel error visualizations (Image | GT | Pred | Overlay | TP/FP/FN Error)
├── frontend/                    # React + Tailwind CSS dashboard (Vite)
├── inference/                   # Global-local 1:1 tiled inference, thin-ridge refinement, overlays & GeoJSON export
├── models/
│   ├── spatial_spectral/        # Contribution A (SpectralInputAdapter, TokenAwareSpatialAttention, Alignment)
│   ├── sensor_adaptation/       # Contribution B (SAREncoder, CrossModalSensorAlignment, TextConditionedSensorFusion)
│   ├── global_context/          # Contribution C (GlobalSceneEncoder, LocalTileFeatureEnhancer, OverlapConsistency)
│   └── ...                      # Core ImageEncoder, TextEncoder, CrossModalAttention, MultiScaleFeatureFusion, Decoder
├── preprocessing/               # Augmentations & rasterio/PIL geospatial I/O
├── training/                    # Train loop, validation, losses (BCE, Dice, Focal, Boundary, SoftClDice, InfoNCE)
├── tests/                       # 29 unit & API integration tests
└── requirements.txt
```

---

## 4. Quickstart

### Install Dependencies
```bash
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

### Run Automated Tests
```powershell
$env:USE_TF="0"; $env:USE_TORCH="1"; $env:HF_HUB_OFFLINE="1"; pytest -v
```

### Reproduce Datasets & Training
*(Large imagery rasters and `.pt` checkpoints are excluded from Git via `.gitignore`.)*
```bash
python datasets/prepare_refsegrs.py --download --dataset-root data/RefSegRS --output-manifest data/refsegrs_manifest.jsonl
python datasets/prepare_s1s2_water.py --train-scenes 1 5 6 7 --val-scenes 8 9 --out-dir data/s1s2_water_paired --manifest-out data/s1s2_paired_manifest.jsonl
python training/train.py --config configs/unified_all_classes.yaml --manifest data/unified_all_classes_manifest.jsonl --output-dir checkpoints/textgeoseg_unified
```

### Launch Web Application
```powershell
$env:USE_TF="0"; $env:USE_TORCH="1"; $env:HF_HUB_OFFLINE="1"; python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/` in your browser.
