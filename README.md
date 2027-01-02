<div align="center">

# TextGeoSeg
### Edge-Guided, Prompt-Invariant & Multi-Sensor Text-Guided Geospatial Segmentation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](models/textgeoseg.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/app.py)
[![React + Tailwind](https://img.shields.io/badge/React-Tailwind_UI-61DAFB?style=flat-square&logo=react&logoColor=black)](frontend/src/App.jsx)
[![Tests](https://img.shields.io/badge/Tests-41%20Passed-10B981?style=flat-square)](tests/)

**TextGeoSeg** transforms high-resolution satellite imagery (Optical RGB, 6-band Sentinel-2, and/or Sentinel-1 SAR) and free-form natural-language prompts into **boundary-sharp, query-conditioned pixel segmentation masks** with georeferenced **PNG / GeoTIFF / GeoJSON** export.

</div>

---

## Qualitative Input → Prompt → Boundary Output Showcase

> Held-out validation predictions produced by `checkpoints/textgeoseg_edge_prompt/best.pt` (`384×384` global-local tiled inference + RGB-guided boundary snapping + prompt-invariant query ensembling):

<p align="center">
  <img src="docs/assets/qualitative_showcase.png" alt="TextGeoSeg Held-Out Qualitative Showcase" width="100%"/>
</p>

<details>
<summary>View individual high-resolution category panels &amp; thin-topology diagnostics</summary>

| Target Category | Natural-Language Prompt | Held-Out Visual |
|---|---|---|
| **Buildings** | *"Can you highlight all urban buildings and rooftops?"* | ![Building](evaluation/visuals/edge_prompt/building.png) |
| **Roads** | *"Trace paved roads and street networks in this area."* | ![Road](evaluation/visuals/edge_prompt/road.png) |
| **Agriculture** | *"Identify agricultural fields near water bodies."* | ![Agriculture](evaluation/visuals/edge_prompt/agriculture.png) |
| **Water / Rivers** | *"Identify all rivers and surface water bodies."* | ![Water](evaluation/visuals/edge_prompt/water.png) |
| **Forest Canopy** | *"Outline dense tree canopy and forested regions."* | ![Forest](evaluation/visuals/edge_prompt/forest.png) |

</details>

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture.png" alt="TextGeoSeg Unified Architecture Diagram" width="100%"/>
</p>

### Core Contributions & Latest Upgrades

| Module | What It Solves | Implementation |
|---|---|---|
| **Contribution A — Spatial-Spectral Decoding** | Exploits Sentinel-2 `NIR (B8)` & `SWIR (B11, B12)` indices (`NDWI`, `MNDWI`, `NDVI`) without fabricating bands on RGB; word-level attention at stride-8 | [`models/spatial_spectral/`](models/spatial_spectral/) |
| **Contribution B — Optical–SAR Adaptation** | Log-dB speckle-robust Sentinel-1 radar (`VV` / `VV+VH`) encoder, symmetric InfoNCE alignment, and missing-modality-safe gated fusion | [`models/sensor_adaptation/`](models/sensor_adaptation/) |
| **Contribution C — Global-Local Context** | Injects full-scene `8×8` macro tokens + tile coordinates `[y0, x0, y1, x1]` with overlap consistency and raised-cosine seam blending | [`models/global_context/`](models/global_context/) |
| **Edge-Guided Boundary Refinement** | Stride-1 residual edge branch (`edge_head` + `edge_fuse`), multi-scale Sobel & 3 px contour loss, `SoftClDiceLoss`, and top-hat RGB-guided snapping | [`models/segmentation_decoder.py`](models/segmentation_decoder.py), [`inference/mask_refinement.py`](inference/mask_refinement.py) |
| **Prompt-Invariant Language Understanding** | Top-2 unfrozen `all-MiniLM-L6-v2` + 2-layer GELU MLP, 20-style synonym/QA training augmentation, canonical query ensembling, and optional 3-view flip TTA | [`preprocessing/prompt_augmentation.py`](preprocessing/prompt_augmentation.py), [`adaptation/prompt_bank.py`](adaptation/prompt_bank.py) |

---

## Training Progression & Verified Benchmarks

### Edge-Guided + Prompt-Invariant Colab Training (`384×384`, 10 Epochs)

<p align="center">
  <img src="docs/assets/training_curves.png" alt="Colab Edge-Prompt Training Curves" width="100%"/>
</p>

- **Validation Gain Across 10 Epochs** ([`history.json`](checkpoints/textgeoseg_edge_prompt/history.json)):
  - **IoU:** `0.4940` → **`0.5700`** | **Dice:** `0.6259` → **`0.6988`** (`0.7009` peak at Epoch 8) | **Boundary F1:** `0.6621` → **`0.7429`** (`0.7436` peak at Epoch 8)

### Quantitative Benchmark Summary (`evaluation/reports/`)

| Benchmark / Split | Configuration | IoU | Dice / F1 | Boundary F1 | Notes |
|---|---|---|---|---|---|
| **Multi-Domain Val (`n = 151`)** | `v4` Baseline → `Unified v3` | `0.4279 →` **`0.4898`** | `0.5398 →` **`0.6022`** | `0.4568 →` **`0.5529`** | `+9.61 pts` Boundary F1; Small Objects `0.3163` IoU |
| **Colab Edge-Prompt Val (`384×384`)** | `edge_prompt` (Epoch 10) | **`0.5700`** | **`0.6988`** | **`0.7429`** | Synchronized `1:1` crops + prompt aug + edge head |
| **S1S2 Unseen Cross-Sensor (`n = 24`)** | Optical Only | **`0.8607`** | **`0.9204`** | **`0.8753`** | [`tta_ps_optical.json`](evaluation/reports/tta_ps_optical.json) |
| **S1S2 Unseen Cross-Sensor (`n = 24`)** | Optical + SAR Fused | **`0.8583`** | **`0.9185`** | **`0.8669`** | `96.00%` precision ([`tta_ps_optical_sar.json`](evaluation/reports/tta_ps_optical_sar.json)) |
| **S1S2 Unseen Cross-Sensor (`n = 24`)** | SAR Only (No Optical) | **`0.7185`** | **`0.8065`** | **`0.5825`** | [`tta_ps_sar.json`](evaluation/reports/tta_ps_sar.json) |
| **Large `1024×1024` Tiled LoveDA** | `Unified` vs `v4` | **`+5.98 pts`** | — | — | `48.8%` lower overlap seam disagreement |

---

## Project Structure

```
TextGeoSeg/
├── adaptation/                  # Label-free prompt ensembling (M1), view voting (M2), gate TTA & paired bootstrap stats
├── backend/                     # FastAPI API (model/sensor selection, SAR gating, SQLite history, PNG/GeoTIFF/GeoJSON)
├── checkpoints/                 # Training histories & loss/metric curves (.pt weights excluded via .gitignore)
├── configs/                     # colab_edge_prompt.yaml, unified_all_classes.yaml, ablations & baseline configs
├── datasets/                    # RefSegRS, LoveDA, S2-Water, S1S2-Water, prepare_colab_all.py & leakage validator
├── docs/                        # ARCHITECTURE.md, DATASETS.md, RESEARCH_REPORT.md & visual assets/
├── evaluation/                  # Ablation, boundary, cross-region, cross-sensor benchmarks, reports/ & visuals/
├── frontend/                    # React + Tailwind CSS dashboard (threshold, opacity, edge refinement, prompt & flip TTA)
├── inference/                   # Global-local 1:1 tiled inference, RGB-guided edge snapping, overlays & GeoJSON export
├── models/                      # ImageEncoder, TextEncoder, Hybrid Fusion, Edge-Guided Decoder + Contrib A / B / C
├── preprocessing/               # Native-crop image/mask augmentor, 20-style prompt augmentor & rasterio geospatial I/O
├── training/                    # AMP-safe training loop, validation & Boundary / EdgeContour / SoftClDice / InfoNCE losses
└── tests/                       # 41 automated unit & API integration tests
```

---

## Quickstart

### 1. Install Dependencies & Build Frontend
```bash
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

### 2. Run Automated Tests (`41 passed`)
```powershell
$env:USE_TF="0"; $env:USE_TORCH="1"; $env:HF_HUB_OFFLINE="1"; python -m pytest tests -v
```

### 3. Prepare All Datasets & Train on GPU (Colab Ready)
*(Large rasters and `.pt` checkpoints are excluded from Git via `.gitignore`.)*
```bash
python datasets/prepare_colab_all.py
python training/train.py --config configs/colab_edge_prompt.yaml --manifest data/colab_edge_prompt_manifest.jsonl
```

### 4. Launch Interactive Web Dashboard
```powershell
$env:USE_TF="0"; $env:USE_TORCH="1"; $env:HF_HUB_OFFLINE="1"; python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser to upload RGB/GeoTIFF/SAR imagery, enter any natural-language query, toggle **Prompt-Invariant Query Ensembling** and **Multi-View Boundary TTA**, inspect confidence heatmaps, and export **PNG / GeoTIFF / GeoJSON**.
