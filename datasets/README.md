# Remote Sensing Datasets for TextGeoSeg

## 1. Candidate Dataset Assessment

| Dataset | Supervision Type | Text Queries Included? | Spatial Resolution / Domain | Licensing & Notes |
|---|---|---|---|---|
| **RefSegRS** | Pixel-level referring segmentation masks | **Yes** (natural-language referring expressions) | 0.13m–0.3m aerial/remote sensing | Primary benchmark for true referring-expression remote sensing segmentation. |
| **LoveDA** | 7-class land-cover pixel masks (Building, Road, Water, Barren, Forest, Agriculture, Background) | No (convert class/spatial-relation rules into queries) | 0.3m Urban & Rural (Nanjing, Changzhou, Wuhan) | CC-BY-NC-SA / research use; built-in Urban vs Rural domain shift for cross-region evaluation. |
| **SpaceNet (v1/v2/v3/v5)** | Vector building footprints & road graphs (GeoJSON -> raster masks) | No (query templates + spatial context) | ~0.3m–0.5m multi-city optical | CC-BY-SA 4.0 via AWS Open Data; ideal for multi-city geographic generalization splits. |
| **iSAID** | Instance segmentation masks (15 object classes) | No (instance attributes + spatial queries) | DOTA aerial imagery | Research use; strong for small dense objects (vehicles, ships, storage tanks). |
| **ISPRS Potsdam / Vaihingen** | High-res urban 6-class pixel masks (+ DSM/IRRG) | No (template / spatial-relation queries) | 5cm / 9cm GSD | Research use with registration; sharp building/tree/road boundaries. |
| **VRSBench** | Vision-language captions, VQA, and visual grounding (boxes) | Yes (rich text, but **not pixel masks**) | Aerial/satellite scenes | Useful for text pretraining/evaluation of language grounding; do **not** treat bounding boxes or captions as pixel masks. |

## 2. Manifest Format (`JSONL`)

Prepare real training/validation/test manifests using one JSON object per line:

```json
{"image_path": "/path/to/img_001.tif", "mask_path": "/path/to/mask_001.png", "query": "Segment all buildings near the river.", "region_id": "wuhan_tile_12", "category": "building"}
```

Always split by `region_id` using `split_manifest_by_region()` in `datasets/triplet_dataset.py` so overlapping or adjacent tiles from the same city/scene never leak across train, val, and test sets.
