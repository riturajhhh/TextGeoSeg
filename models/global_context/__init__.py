"""Contribution C: Global-Local Context-Aware Spatial Preservation modules."""

from models.global_context.context_fusion import GlobalLocalContextFusion
from models.global_context.global_encoder import GlobalContextFeatures, GlobalSceneEncoder
from models.global_context.local_encoder import LocalTileFeatureEnhancer
from models.global_context.overlap_consistency import (
    OverlapConsistencyLoss,
    confidence_weighted_tile_window,
)

__all__ = [
    "GlobalContextFeatures",
    "GlobalLocalContextFusion",
    "GlobalSceneEncoder",
    "LocalTileFeatureEnhancer",
    "OverlapConsistencyLoss",
    "confidence_weighted_tile_window",
]
