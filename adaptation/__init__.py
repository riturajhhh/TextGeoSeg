"""Label-free test-time adaptation utilities for TextGeoSeg.

This package wraps the trained TextGeoSeg model at inference time and never
modifies its weights. It exposes cheap baselines first (prompt ensembling and
test-time view voting) and, in later steps, parameter-efficient test-time
adaptation of prompts and sensor fusion.
"""

from adaptation.prompt_bank import (
    DEFAULT_TEMPLATES,
    build_prompt_bank,
    encode_prompt_bank,
    ensemble_text_features,
)
from adaptation.view_voting import apply_view, invert_view, available_views

__all__ = [
    "DEFAULT_TEMPLATES",
    "build_prompt_bank",
    "encode_prompt_bank",
    "ensemble_text_features",
    "apply_view",
    "invert_view",
    "available_views",
]
