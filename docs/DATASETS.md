# TextGeoSeg Dataset Documentation & Anti-Leakage Protocol

## 1. Datasets & Manifest Inventory

| Manifest File | Total Records | Train | Val | Test | Modalities Included | Validation Status (`validate_manifest`) |
|---|---|---|---|---|---|---|
| `data/refsegrs_manifest.jsonl` | `4,420` | `2,172` | `431` | `1,817` | Optical RGB (RefSegRS referring expressions) | Official fixed geographic/split assignment preserved |
| `data/multispectral_manifest.jsonl` | `2,443` | `475` | `151` | `1,817` | `optical_rgb`: `2,362` (RefSegRS + LoveDA Urban/Rural + Road-Rich + Hard Negatives); `sentinel2_6band`: `81` | `is_valid=True`, zero dimension/CRS mismatches, zero cross-split overlaps |
| `data/s1s2_paired_manifest.jsonl` | `72` | `48` | `24` | `0` | `optical_sar`: `72` aligned Sentinel-1 (VV, VH) + Sentinel-2 (6-band) tiles from 6 scenes (`1,5,6,7` train; `8,9` val) | `is_valid=True`, zero mismatches, zero cross-split overlaps |
| `data/optical_sar_manifest.jsonl` | `2,515` | `523` | `175` | `1,817` | `optical_rgb`: `2,362`, `sentinel2_6band`: `81`, `optical_sar`: `72` | `is_valid=True`, zero region/image overlaps across splits |

---

## 2. Dataset Sources, Licenses & Preprocessing

1. **RefSegRS** (`CC-BY-4.0`, `0.13m–0.3m` RGB): Referring-expression binary masks across urban buildings, vehicles, paved roads, sidewalks, impervious surfaces, and empty terrain. Train/Val splits kept isolated from the `1,817`-sample Test split (`test` never touched during training or threshold tuning).
2. **LoveDA** (`CC-BY-NC-SA` / Research, `0.3m` RGB): Curated Urban (`Nanjing/Changzhou/Wuhan`) and Rural subsets plus `100` road-rich scenes (`405` triplets) with class-to-prompt mappings (`road`, `building`, `water`, `forest`, `agriculture`) and verified hard-negative prompts (non-river scenes with river queries, non-road scenes with road queries, explicitly marked `is_negative=True`).
3. **Earth Surface Water (`giswqs/s2-water-dataset`)** (`CC-BY-4.0`, `10m/20m` 6-band Sentinel-2 `B2, B3, B4, B8, B11, B12`): Linked to `81` water scenes with `spectral_path` pointing to real `uint16` 6-band GeoTIFFs normalized by `2500.0` (clipped `[0, 1]`).
4. **S1S2-Water (`idomogalla/s1s2_water`)** (`CC-BY-4.0`, Sentinel-1 `VV/VH int16` + Sentinel-2 `6-band uint16` + water masks + `s1_msk`/`s2_msk` validity masks): Prepared via `datasets/prepare_s1s2_water.py` using `rasterio.windows.from_bounds` CRS bounding-box intersection (`EPSG:32652`) to align S1 (`12200×12200`) and S2 (`10980×10980`) rasters into `512×512` paired tiles without loading full scenes into RAM. Scenes `{1, 5, 6, 7}` are strictly assigned to `train`, and scenes `{8, 9}` are strictly isolated in `val`.

---

## 3. Data Integrity & Missing-Modality Guarantees
- **Explicit Null-Mask Handling**: Verified hard-negative records carry `mask_path` or `is_negative=True` (`category` prefixed `neg_`), never confused with missing ground truth (`ambiguous_null_masks == 0`).
- **No Band Fabrication**: `Optical RGB` records carry `band_mask=[0,0,0]` for extra bands and `has_sar=0`; `SAR-only` evaluation zeroes optical channels via `has_optical=0` without synthesizing fake RGB imagery.
- **Geospatial Preservation**: Georeferenced GeoTIFF uploads and exports retain `CRS` and affine `transform` in `preprocessing/image_loader.py`, `backend/app.py`, and `inference/visualization.py`.
