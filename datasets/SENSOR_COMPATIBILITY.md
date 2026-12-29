# Optical & SAR Dataset Compatibility Report (Contribution B)

## 1. Evaluated Remote Sensing Datasets

| Dataset | Sensors & Bands | Spatial Resolution | Annotation Type | Text Queries? | Acquisition & Geo Metadata | License & Suitability |
|---|---|---|---|---|---|---|
| **RefSegRS** | Optical RGB (3-band) | `0.13m–0.3m` | Pixel-wise binary masks | **Yes** (natural-language referring expressions) | Fixed `train`/`val`/`test` splits (`2,172`/`431`/`1,817`) | **CC-BY-4.0**. Primary benchmark for referring-expression precision & small objects. |
| **LoveDA** | Optical RGB (3-band) | `0.3m` | 7-class land-cover masks | Mapped from verified class masks + spatial context | Urban (Nanjing/Changzhou/Wuhan) vs Rural domains | Research / CC-BY-NC-SA. Ideal for cross-region Urban→Rural generalization & road/building/water masks. |
| **Earth Surface Water (`giswqs/s2-water-dataset`)** | Sentinel-2 Optical (6-band: `B2, B3, B4, B8, B11, B12`) | `10m` (`B2/B3/B4/B8`), `20m` (`B11/B12`) | Binary water masks (`0`/`1`) | Class-to-prompt mapping (`"Segment all rivers..."`, etc.) | Global scenes, `uint16` GeoTIFFs (`64` train / `31` val) | **CC-BY-4.0**. Real 6-band NIR/SWIR supervision for SpectralInputAdapter (Contribution A2). |
| **S1S2-Water (`idomogalla/s1s2_water`)** | **Paired Sentinel-1 SAR (`VV, VH`, `int16`) + Sentinel-2 (`6-band`, `uint16`)** | `10m` (Sentinel-2) & `10m` resampled Sentinel-1 | Binary water masks + validity masks + DEM | Class-to-prompt mapping (water/river queries; no manual referring text) | Georeferenced GeoTIFFs (e.g. `EPSG:32652`) + STAC `meta.json` timestamps | **CC-BY-4.0**. Paired optical–SAR alignment verified via CRS bounds intersection (`from_bounds`) + validity mask checks. |
| **SEN1-2 / SEN12MS** | Sentinel-1 (`VV, VH`) + Sentinel-2 (`13-band`) | `10m–60m` | Coarse MODIS land-cover (`500m` upsampled) | None (requires class mapping) | Multi-season global | Too coarse (`500m` label noise) and ~100+ GB for local CPU/16 GB RAM; `S1S2-Water` provides crisp `10m` pixel masks instead. |

---

## 2. Spatial Registration & Missing-Modality Protocol
1. **CRS & Bounds Alignment (`prepare_s1s2_water.py`)**: Because `s1` (`12200×12200`) and `s2` (`10980×10980`) in `idomogalla/s1s2_water` have different pixel dimensions, patches are extracted strictly by **geographic bounding-box intersection** (`rasterio.windows.from_bounds` in shared UTM CRS) rather than raw pixel indices, and checked against both `s1_msk` and `s2_msk` validity masks.
2. **Class-to-Prompt Transparency**: Water masks from `S2-Water` and `S1S2-Water` are mapped deterministically to surface-water/river prompts (`WATER_PROMPTS`) and explicitly tagged with `sensor="sentinel2_6band"` or `sensor="optical_sar"`; they are never represented as manually written referring expressions.
3. **No Fabricated Bands**: RGB-only records (`RefSegRS`, `LoveDA`) carry `band_mask=[0,0,0]` and `has_sar=0`; missing modalities are masked cleanly in `SpectralInputAdapter` and `TextConditionedSensorFusion`.
