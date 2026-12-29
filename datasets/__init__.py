"""Datasets package for TextGeoSeg."""

from datasets.triplet_dataset import (
    GeoTextTripletDataset,
    SyntheticGeoSmokeDataset,
    TripletRecord,
    load_triplet_manifest,
    split_manifest_by_region,
)

__all__ = [
    "GeoTextTripletDataset",
    "SyntheticGeoSmokeDataset",
    "TripletRecord",
    "load_triplet_manifest",
    "split_manifest_by_region",
]
