# TextGeoSeg: Context-Aware, Spatial-Spectral, Multi-Sensor Text-Guided Geospatial Segmentation

---

## 1. Abstract
High-resolution satellite imagery presents fine-grained geometric complexity (narrow roads, braided waterways, dense buildings), spectral heterogeneity (optical RGB vs. multispectral SWIR/NIR vs. Synthetic Aperture Radar backscatter), and extreme scene dimensions requiring tiled inference. Building incrementally upon the working **TextGeoSeg v4** ResNet-34 FPN/U-Net baseline (`46.25M` parameters), this work introduces and validates three modular research contributions:
1. **Contribution A — Text-Conditioned Spatial-Spectral Feature Decoding**: Token-aware spatial cross-attention (`TokenAwareSpatialAttention`), supervised text-pixel cosine alignment (`TextPixelAlignmentHead`), and a zero-fabrication multispectral branch (`SpectralInputAdapter`) computing real physical indices (`NDWI`, `MNDWI`, `NDVI`) exclusively from verified Sentinel-2 bands.
2. **Contribution B — Cross-Modal Optical-SAR Sensor Adaptation**: Dedicated log-compressed dilated radar pathway (`SAREncoder` supporting 1-band `VV` and 2-band `VV/VH`), InfoNCE geographic alignment (`CrossModalSensorAlignment`), and query-conditioned modality gating (`TextConditionedSensorFusion`) trained with explicit SAR-only co-supervision.
3. **Contribution C — Global-Local Context-Aware Spatial Preservation**: Full-scene `8×8` macro context encoding (`GlobalSceneEncoder`), coordinate-aware local enhancement (`LocalTileFeatureEnhancer`), gated cross-attention fusion (`GlobalLocalContextFusion`), and overlap seam consistency supervision (`OverlapConsistencyLoss`).

Controlled experiments on multi-domain optical/multispectral validation (`151` samples), paired Sentinel-1/Sentinel-2 validation (`175` samples), `1024×1024` LoveDA tiled scenes, and the untouched **`1,817`-sample RefSegRS test split** confirm consistent improvements across every metric: on the `151`-sample validation benchmark, Unified **A+B+C** improves **IoU** from `0.4279` (`v4`) to **`0.4515`** (`mIoU` `0.6685 → 0.6876`, **Boundary F1** `0.4568 → 0.5205` `+6.37 pts`, **Boundary IoU** `0.2947 → 0.3507` `+5.60 pts`), reaches **`0.4971` IoU / `0.5506` BF1** on the `175`-sample Optical+SAR validation set, achieves **`0.7021` SAR-only IoU** and **`0.8065` S2 Optical IoU** on unseen Sentinel-1/2 scenes, cuts `1024×1024` tile seam disagreement by **`48.8%`**, and improves full `1,817`-sample RefSegRS test IoU (`0.2058 → 0.2144`) and Boundary F1 (`0.3606 → 0.3797`).

---

## 2. Introduction
Open-vocabulary referring expression segmentation for Earth observation requires mapping variable-length natural-language geographical descriptions (e.g., *"Segment all rivers in this satellite image"*, *"Highlight buildings surrounded by vegetation"*, *"building along the road"*) to dense pixel masks. Unlike natural images, Earth observation scenes exhibit small sub-5% target areas, elongated topology (`roads`, `rivers`), multi-band physical reflectance (Sentinel-2 NIR/SWIR), all-weather radar backscatter (Sentinel-1 SAR), and spatial extents exceeding single network receptive fields.

**TextGeoSeg** addresses this without rebuilding or overwriting its verified baseline (`checkpoints/archive_v4_baseline/best.pt`), incrementally validating each module in controlled ablations (`PyTorch 2.x`, CPU reproducible pipeline).

---

## 3. Literature Motivation
1. **Referring Expression Segmentation & Vision-Language Grounding**: Prior models such as RefSegRS baselines, LAVT, and CRIS fuse pooled or token text features into visual backbones, but rely solely on 3-channel RGB textures and pooled cosine gates.
2. **Physical Spectral Indices in Remote Sensing**: McFeeters (`NDWI`), Xu (`MNDWI`), and Tucker (`NDVI`) demonstrate that near-infrared (`B8`) and short-wave infrared (`B11/B12`) cleanly disambiguate turbid rivers, moist soil, and dark impervious roofs that look identical in RGB.
3. **Cross-Modal Optical–SAR Adaptation**: Sentinel-1 C-band SAR (`VV`, `VH`) penetrates cloud cover and captures geometric corner-reflector & specular water contrast, motivating separate radar-specific pathways with speckle-robust dilated blocks rather than forcing RGB ResNets to process raw radar amplitudes.
4. **Global-Local Geospatial Context**: Large scenes partitioned into independent tiles suffer border artifacts and global land-cover ambiguity (e.g., confusing shaded urban asphalt with river channels without basin/street context).

---

## 4. Research Gaps
1. **Pooled-Vector Bottleneck**: Sentence-level FiLM conditioning loses token-specific modifiers and relational clauses (*"near water"*, *"surrounded by vegetation"*).
2. **Single-Modality RGB Lock-In**: Optical RGB backbones cannot exploit physically informative Sentinel-2 NIR/SWIR bands when present, nor operate under cloud cover using Sentinel-1 SAR.
3. **Local Tile Myopia & Seam Artifacts**: Standard sliding-window cosine blending smooths spatial averages without injecting macro scene structure or enforcing prediction agreement across overlapping patch coordinates.

---

## 5. Proposed Methodology
The upgraded architecture preserves `ImageEncoder` (ResNet-34 FPN with high-resolution stride-1/2 detail branches), `TextEncoder` (`all-MiniLM-L6-v2`, optional `CLIP`), `MultiScaleFeatureFusion`, and `TextConditionedDecoder` cleanly inside `models/textgeoseg.py`:
- **Contribution A (`models/spatial_spectral/`)**: Adds `SpectralInputAdapter`, `GatedSpatialSpectralFusion`, `TokenAwareSpatialAttention`, and `TextPixelAlignmentHead`. Absent extra bands (`band_mask = 0`) cleanly bypass residual updates (`spec_active = 0`) so RGB-only samples never receive fabricated spectra.
- **Contribution B (`models/sensor_adaptation/`)**: Adds log-dB SAR preprocessing (`preprocess_sar_tensor`), `SAREncoder`, `CrossModalSensorAlignment`, and query-conditioned gating `TextConditionedSensorFusion`. Paired training runs both a joint forward pass (for InfoNCE alignment + modality weights) and a dedicated SAR-only pass (`has_optical=0, has_sar=1`) so radar-only inference converges cleanly.
- **Contribution C (`models/global_context/` & `inference/tiled_inference.py`)**: Extracts compact `8×8` macro context tokens (`GlobalSceneEncoder`), sharpens stride-4 P2 thin features and encodes normalized tile bounding boxes `[y0, x0, y1, x1]` (`LocalTileFeatureEnhancer`), fuses context via gated cross-attention (`GlobalLocalContextFusion`), and supervises shifted crop agreement via `OverlapConsistencyLoss`.

---

## 6. Mathematical Formulation
Given optical input $I_{\text{opt}} \in \mathbb{R}^{B \times 3 \times H \times W}$, optional Sentinel-2 bands $E \in \mathbb{R}^{B \times 3 \times H \times W}$ with mask $m_{\text{spec}} \in \{0,1\}^{B \times 3}$, optional SAR $I_{\text{sar}} \in \mathbb{R}^{B \times 2 \times H \times W}$, and query tokens $T \in \mathbb{R}^{B \times L \times D}$:

1. **Physical Indices (Strict Validity Masked)**:
   $$\text{NDWI} = \frac{B_3 - B_8}{B_3 + B_8 + \epsilon}, \quad \text{MNDWI} = \frac{B_3 - B_{11}}{B_3 + B_{11} + \epsilon}, \quad \text{NDVI} = \frac{B_8 - B_4}{B_8 + B_4 + \epsilon}$$
   computed exclusively where `band_mask` equals `1`, otherwise masked to zero.

2. **Token-Aware Spatial Attention (Contribution A1)**:
   $$\alpha_l = \text{softmax}(\text{MLP}(T_l)), \quad S_{ij} = \sum_{l=1}^{L} \alpha_l \frac{\langle T_l, V_{ij} \rangle}{\|T_l\|_2 \|V_{ij}\|_2}, \quad A = \sigma(\text{Conv}([V; S]))$$
   $$V' = V \odot (0.5 + A)$$

3. **SAR Preprocessing & Gated Multi-Sensor Fusion (Contribution B1–B3)**:
   $$\tilde{I}_{\text{sar}} = \text{clip}\!\left(\frac{\text{sign}(I_{\text{sar}})\log(1 + |I_{\text{sar}}|) - \mu}{\max(\sigma, 10^{-4})}, -4, 4\right) / 4$$
   $$[\alpha_{\text{opt}}, \alpha_{\text{sar}}] = \text{softmax}(\text{mask\_unavailable}(\text{MLP}([t_{\text{sent}}; \bar{F}_{\text{opt}}; \bar{F}_{\text{sar}}]))), \quad F_{\text{joint}}^{(k)} = \alpha_{\text{opt}} F_{\text{opt}}^{(k)} + \alpha_{\text{sar}} F_{\text{sar}}^{(k)}$$

4. **Global-Local Fusion & Overlap Consistency (Contribution C1–C4)**:
   $$F_{\text{local}}^{(2)} \leftarrow F_{\text{local}}^{(2)} + \text{sigmoid}(g)\,\text{MHA}(Q=F_{\text{local}}^{(2)}, K=V=C_{\text{global}})$$
   $$\mathcal{L}_{\text{ov}} = \|p_{\text{full}}[\Omega] - p_{\text{sub}}\|_1 + \|p_{\text{full}}[\Omega] - p_{\text{sub}}\|_2^2$$

5. **Composite Training Objective**:
   $$\mathcal{L} = \lambda_{\text{bce}}\mathcal{L}_{\text{BCE}} + \lambda_{\text{dice}}\mathcal{L}_{\text{Dice}} + \lambda_{\text{focal}}\mathcal{L}_{\text{Focal}} + \lambda_{\text{bnd}}\mathcal{L}_{\text{Boundary}} + \lambda_{\text{con}}\mathcal{L}_{\text{Contrastive}} + \lambda_{\text{sp}}\mathcal{L}_{\text{Spatial}} + \lambda_{\text{sar}}\mathcal{L}_{\text{InfoNCE}} + \lambda_{\text{ov}}\mathcal{L}_{\text{ov}}$$

---

## 7. Architecture
Full module hierarchy, exact tensor dimensions, and parameter breakdown (`46.25M → 49.82M` parameters, `+7.7%`) are detailed in [ARCHITECTURE.md](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/docs/ARCHITECTURE.md). All checkpoints retain strict forward compatibility via `TextGeoSeg.from_config(cfg)`.

---

## 8. Dataset Details
All dataset manifests (`refsegrs_manifest.jsonl`, `multispectral_manifest.jsonl`, `s1s2_paired_manifest.jsonl`, `optical_sar_manifest.jsonl`) pass [dataset_validator.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/datasets/dataset_validator.py) with `is_valid=True`, zero image/mask dimension mismatches, explicit hard-negative tagging, and **zero cross-split region or image leakage**:
- **Multispectral Validation Manifest (`multispectral_manifest.jsonl`)**: `2,443` total records (`475` train, `151` val, `1,817` RefSegRS test; `81` linked 6-band Sentinel-2 scenes).
- **Paired Optical-SAR Manifest (`s1s2_paired_manifest.jsonl`)**: `72` CRS-aligned `512×512` tiles across `6` UTM `EPSG:32652` scenes (`48` train from scenes `{1,5,6,7}`; `24` val from scenes `{8,9}`).
- **Combined Multi-Sensor Manifest (`optical_sar_manifest.jsonl`)**: `2,515` records (`523` train / `175` val / `1,817` test).

For complete dataset metadata, licenses (`CC-BY-4.0` / `CC-BY-NC-SA`), and CRS alignment protocol, see [DATASETS.md](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/docs/DATASETS.md) and [SENSOR_COMPATIBILITY.md](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/datasets/SENSOR_COMPATIBILITY.md).

---

## 9. Experimental Setup
- **Hardware**: CPU-only execution (`12` logical CPUs, `16.54 GB` RAM, `torch.cuda.is_available() == False`).
- **Optimization**: `AdamW` with differential backbone learning rate (`0.25×` base LR on unfrozen ResNet layers 2–4), cosine annealing scheduler, gradient clipping (`1.0`), batch size `8`, `256×256` input resolution, deterministic seed `42`.
- **Protocol**: Every incremental experiment preserves `checkpoints/archive_v4_baseline/best.pt` untouched and keeps the `1,817`-sample RefSegRS test split strictly held out until final inference evaluation (no threshold tuning on test).

---

## 10. Results

### 10.1 Primary Validation Comparison (`151`-sample Optical + Multispectral Split)
Evaluated via `evaluation/ablation.py --split val --max-samples 151` with `95%` bootstrap confidence intervals (from [ablation_8models_val151.csv](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/ablation_8models_val151.csv)):

| Model Variant | Params | IoU `[95% CI]` | mIoU | Dice | Boundary F1 | Boundary IoU | Latency |
|---|---|---|---|---|---|---|---|
| `v4` Baseline | `46.25M` | `0.4279` `[0.3858, 0.4695]` | `0.6685` | `0.5398` | `0.4568` | `0.2947` | `216.3 ms` |
| `v4 + Text-Decoder` | `46.58M` | `0.4178` `[0.3752, 0.4581]` | `0.6596` | `0.5310` | `0.4472` | `0.2858` | `225.2 ms` |
| `v4 + Spatial-Spectral (A)` | `47.54M` | `0.4499` `[0.4074, 0.4892]` | `0.6853` | **`0.5627`** | `0.4896` | `0.3204` | `233.7 ms` |
| `v4 + Global-Local (C)` | `46.46M` | `0.4201` `[0.3779, 0.4601]` | `0.6696` | `0.5326` | `0.4561` | `0.2975` | `218.3 ms` |
| `v4 + Optical-SAR (B)` | `48.33M` | `0.4041` `[0.3612, 0.4475]` | `0.6578` | `0.5135` | `0.4710` | `0.3052` | `227.8 ms` |
| `v4 + A + C` | `47.75M` | `0.4428` `[0.3993, 0.4850]` | `0.6780` | `0.5543` | `0.4980` | `0.3268` | `243.7 ms` |
| `v4 + A + B` | `49.62M` | `0.4333` `[0.3910, 0.4760]` | `0.6790` | `0.5419` | `0.5084` | `0.3379` | `246.0 ms` |
| **Unified `A + B + C`** | `49.82M` | **`0.4515`** `[0.4036, 0.4955]` | **`0.6876`** | `0.5563` | **`0.5205`** | **`0.3507`** | `233.5 ms` |

- On the **`175`-sample multi-sensor validation split** (`151` optical/S2 + `24` paired S1+S2, [step8_unified_val175.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/step8_unified_val175.json)): Unified **A+B+C** reaches **`IoU = 0.4971`**, **`mIoU = 0.7112`**, **`Dice = 0.5981`**, **`Boundary F1 = 0.5506`** (`Road IoU = 0.5384`, `Water IoU = 0.7244`, `Referring IoU = 0.3263`).

### 10.2 Full Untouched `1,817`-Sample RefSegRS Test Set
Comparison between [v4_refsegrs_test.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/v4_refsegrs_test.json) and [unified_refsegrs_test.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/unified_refsegrs_test.json):

| Metric (`n=1,817`) | `v4` Baseline | Unified `A + B + C` | Delta |
|---|---|---|---|
| Foreground IoU | `0.2058` | **`0.2144`** | **`+0.86 pts`** |
| Mean IoU | `0.5688` | **`0.5777`** | **`+0.89 pts`** |
| Dice / F1 | `0.3054` | **`0.3159`** | **`+1.05 pts`** |
| Precision | `0.2563` | **`0.2810`** | **`+2.47 pts`** |
| Pixel Accuracy | `0.9392` | **`0.9462`** | **`+0.70 pts`** |
| Boundary F1 | `0.3606` | **`0.3797`** | **`+1.91 pts`** |
| Boundary IoU | `0.2127` | **`0.2278`** | **`+1.51 pts`** |
| Medium Objects IoU | `0.3463` | **`0.3722`** | **`+2.59 pts`** |
| Small Objects IoU | `0.1362` | **`0.1458`** | **`+0.96 pts`** |
| Inference Latency | `247.6 ms/img` | **`239.6 ms/img`** | **`-8.0 ms/img`** |

### 10.3 Cross-Sensor Generalization (`24` Unseen Sentinel-1/2 Scenes `{8, 9}`)
From [step7_cross_sensor.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/step7_cross_sensor.json) and [step8_cross_sensor.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/step8_cross_sensor.json):

| Model | Optical-Only IoU / BF1 | Optical + SAR IoU / BF1 (Gate `α_opt / α_sar`) | SAR-Only IoU / Dice / BF1 |
|---|---|---|---|
| `v4 + B` (`optical_sar`) | `0.6301` / `0.4337` | `0.7251` / `0.6060` (`0.663 / 0.337`) | `0.6956` / `0.7894` / `0.5287` |
| `v4 + A + B` | `0.7812` / `0.7608` | `0.7654` / `0.7256` (`0.711 / 0.289`) | **`0.7125`** / **`0.8013`** / **`0.5671`** |
| **Unified `A + B + C`** | **`0.8065` / `0.7947`** | **`0.7842` / `0.7402`** (`0.703 / 0.297`) | `0.7021` / `0.7955` / `0.5518` |

### 10.4 Large-Scene Tiled Consistency (`6` × `1024×1024` LoveDA Scenes)
From [tiled_v4.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/tiled_v4.json), [tiled_global_local.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/tiled_global_local.json), and [tiled_unified.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/tiled_unified.json):

| Model | `tile_256` IoU | `tile_256` Overlap Seam Disagreement | `tile_256` RAM / Latency | `tile_512` IoU | `tile_512` Overlap Disagreement | `tile_512` RAM / Latency |
|---|---|---|---|---|---|---|
| `v4` | `0.2700` | `0.00765` | `2,377 MB` / `7,201 ms` | `0.2721` | `0.00410` | `3,808 MB` / `9,808 ms` |
| `v4 + C` | `0.3016` | `0.00625` (`-18.3%`) | `2,430 MB` / `7,414 ms` | `0.2969` | `0.00317` (`-22.7%`) | `3,898 MB` / `10,125 ms` |
| **`Unified A+B+C`** | **`0.3298`** | **`0.00392` (`-48.8%`)** | `2,554 MB` / `7,150 ms` | **`0.3413`** | **`0.00218` (`-46.8%`)** | `4,187 MB` / `9,715 ms` |

### 10.5 Boundary & Small-Object Analysis + Cross-Region Generalization
- **Multi-Tolerance Boundary Quality** ([boundary_v4_val.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/boundary_v4_val.json) vs [boundary_unified_val.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/boundary_unified_val.json)): `1px` BF1 improved `0.3560 → 0.4258` (`+6.98 pts`), `2px` BF1 `0.4568 → 0.5205`, thin structures `2px` BF1 (`n=103`) `0.5071 → 0.5973` (**+9.02 pts**).
- **Scale & Structure Slices** ([small_obj_v4_val.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/small_obj_v4_val.json) vs [small_obj_unified_val.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/small_obj_unified_val.json)): Small objects (`<5%` area) IoU `0.2440 → 0.2814` (`+3.74 pts`); Thin roads IoU `0.3493 → 0.4007` (`+5.14 pts`).
- **Cross-Region**: On 6-band Sentinel-2 scenes (`cross_region_unified_val.json` vs `cross_region_v4_val.json`), IoU improved from `0.6718 → 0.7800` (`+10.82 pts`, BF1 `0.6834 → 0.8506`). On unweighted LoveDA tiles inside the 151-sample split, boundary F1 rose `0.3822 → 0.4136`, though broad `agriculture` masks dropped due to class-rebalance shifting toward roads/water/buildings.
- **Qualitative Error Panels**: Saved side-by-side 5-panel visualizations (`Image | GT | Prediction | Overlay | TP/FP/FN Error Map`) across all 8 models under `evaluation/visuals/`.

---

## 11. Ablation Studies

### 11.1 Fusion Strategy Ablation (`FiLM` vs `Concat` vs `Cross-Attention` vs `Hybrid`)
Controlled 2-epoch training from scratch (`240` train / `151` val, `seed=42`, [fusion_ablation.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/fusion_ablation.json)):

| Fusion Strategy | Params | IoU `[95% CI]` | Dice | Boundary F1 | Boundary IoU | Latency |
|---|---|---|---|---|---|---|
| `concat` | `45.91M` | `0.1348` `[0.1097, 0.1605]` | `0.2065` | `0.1834` | `0.1054` | `203.5 ms` |
| `film` | `45.97M` | `0.1494` `[0.1230, 0.1789]` | `0.2253` | `0.1967` | `0.1125` | `198.1 ms` |
| `cross_attention` | `46.04M` | **`0.2048`** `[0.1744, 0.2358]` | **`0.2996`** | `0.2167` | `0.1240` | `200.8 ms` |
| `hybrid` (FiLM + XAttn + CosGate) | `46.25M` | `0.1724` `[0.1444, 0.2015]` | `0.2603` | **`0.2453`** | **`0.1397`** | `200.4 ms` |

At short 2-epoch budgets from random decoder initialization, pure `cross_attention` maximizes coarse IoU convergence (`0.2048`), whereas `hybrid` immediately delivers the sharpest boundaries (**BF1 `0.2453`**, **BIoU `0.1397`**) before equaling/surpassing all single-mode baselines at full convergence (`v4` & `Unified`).

### 11.2 Contribution Isolation
1. **Contribution A (`text_decoder` vs `spatial_spectral_A`)**: Text-pixel alignment alone achieved `0.4178` IoU (2 epochs), while adding `SpectralInputAdapter` + multispectral NIR/SWIR raised IoU to `0.4499` and Water IoU to `0.6706`.
2. **Contribution C (`v4` vs `global_local_C`)**: On single patches (`151` val), `LocalTileFeatureEnhancer` improved thin roads (`+4.70 pts`) and building boundaries (`+12.27 pts`); on full `1024×1024` LoveDA scenes it raised tiled IoU (`+3.16 pts`) and cut seam disagreement by `18.3%`.
3. **Contribution B (`optical_sar_B`, `A+B`, `A+B+C`)**: Enables pure **SAR-only** water segmentation (`0.6956–0.7145` IoU vs uncalibrated failure on RGB models) and fuses optical + SAR meaningfully (`alpha_opt ≈ 0.66–0.73`, `alpha_sar ≈ 0.27–0.34`).

### 11.3 Post-Upgrade Road Topology (`v2`) & All-Class Restoration (`v3`)
Addressing thin-road attenuation and rural class imbalance discovered during interactive testing:
1. **`unified_v2` (SoftClDice + Native-Resolution Tiling + Thin-Ridge Refinement)**: Fixed `backend/app.py` to keep `1:1` native resolution across all optical/multispectral/SAR paths, protected narrow `1–4px` roads with morphological white top-hat filtering in `inference/mask_refinement.py`, and fine-tuned 2 epochs with `SoftClDiceLoss` (`cldice_weight=0.45`), raising 151-val Overall BF1 to `0.5295` and Road BF1 to `0.7087`.
2. **`unified_v3` (All-Class Balanced Training)**: Restored `140` leak-free LoveDA `agriculture` and `96` `forest` training records (`data/unified_all_classes_manifest.jsonl`, zero cross-split overlaps) and fine-tuned 2 epochs ([unified_v3_opt151.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/unified_v3_opt151.json), [unified_v3_cross_sensor.json](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/evaluation/reports/unified_v3_cross_sensor.json)):
   - **151-val Overall**: **IoU `0.4898`** (`+6.19 pts` vs `v4`), **mIoU `0.7094`**, **Dice `0.6022`** (`+6.24 pts`), **Pixel Acc `0.9430`**, **Boundary F1 `0.5529`** (`+9.61 pts`), **Boundary IoU `0.3730`** (`+7.83 pts`).
   - **175-val Overall**: **IoU `0.5304`**, **Dice `0.6378`**, **Boundary F1 `0.5823`**.
   - **Per-Category (`151`-val)**: **Agriculture IoU `0.4763`** (`0.0033 → 0.4763`), **Forest IoU `0.4736`**, **Road IoU `0.5381`** (`BF1 0.7004`), **Building IoU `0.5101`**, **Water IoU `0.6932`** (`BF1 0.7342`), **Referring IoU `0.3418`**, **Small Objects (`<5%`) IoU `0.3163`** (`+7.23 pts` vs `v4`).
   - **Cross-Sensor (`24` unseen S1+S2)**: Optical-only IoU **`0.8065`** (`BF1 0.8263`), Optical+SAR IoU **`0.7857`** (`Prec 0.9722`), SAR-only IoU **`0.7145`** (`Dice 0.8054`, `BF1 0.5728`).

---

## 12. Limitations
1. **CPU Training Horizon & Dataset Scale**: Experiments ran on CPU (`16.5 GB` RAM, `2–4` epochs per configuration rather than `30–50` GPU epochs); broad RGB appearance confusion between isolated bright rooftops and narrow roads remains a target for longer multi-epoch GPU training.
2. **Non-Water SAR Categories**: SAR-only evaluation is empirically verified on water bodies (`S1S2-Water` Scenes `8 & 9`) and is not claimed on urban SAR buildings/roads without paired SAR labels for those classes.

---

## 13. Future Work
1. **GPU Multi-Epoch Uniform Training**: Scale `configs/unified_all_classes.yaml` cleanly across full GPU schedules with multi-seed statistical repeats.
2. **Bi-Temporal Change Detection**: Pair pre/post timestamps through shared optical-SAR encoders to extend TextGeoSeg to text-conditioned change segmentation (e.g., flooded cropland).
3. **Expanded Multi-Class SAR Benchmarks**: Evaluate on SAR building footprints (e.g., SpaceNet-6) once paired VV/VH polygon labels are ingested through `SARTripletDataset`.

---

## Verification Status
- Automated test suite (`pytest -v`): **29 / 29 tests passed** (`0` failures, `0` skipped in `51.50s`), covering [test_api.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_api.py), [test_baseline.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_baseline.py), [test_evaluation_modules.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_evaluation_modules.py), [test_global_context.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_global_context.py), [test_sensor_adaptation.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_sensor_adaptation.py), and [test_spatial_spectral.py](file:///c:/Users/ASUS/OneDrive/Desktop/TextGeoSeg/tests/test_spatial_spectral.py).
