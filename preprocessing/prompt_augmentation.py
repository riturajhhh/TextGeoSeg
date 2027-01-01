"""Rich natural-language prompt paraphrase and register augmentation for training."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

from adaptation.prompt_bank import canonical_core

# Diverse synonym banks covering casual, technical, and remote-sensing phrasing
CATEGORY_SYNONYMS: Dict[str, List[str]] = {
    "road": [
        "road",
        "roads",
        "paved road",
        "paved roads",
        "street",
        "streets",
        "highway",
        "highways",
        "asphalt road",
        "road network",
        "roadway",
        "roadways",
        "avenue",
        "lane",
        "lanes",
        "transportation route",
        "pathway",
        "vehicular road",
    ],
    "building": [
        "building",
        "buildings",
        "house",
        "houses",
        "rooftop",
        "rooftops",
        "urban structure",
        "urban structures",
        "residential building",
        "commercial building",
        "industrial building",
        "built-up structure",
        "roof",
        "roofs",
        "man-made structure",
    ],
    "water": [
        "river",
        "rivers",
        "water",
        "water body",
        "water bodies",
        "lake",
        "pond",
        "canal",
        "stream",
        "creek",
        "waterway",
        "reservoir",
        "wetland",
        "surface water",
    ],
    "river": [
        "river",
        "rivers",
        "stream",
        "canal",
        "waterway",
        "water channel",
        "flowing water",
        "water body",
    ],
    "forest": [
        "forest",
        "forests",
        "trees",
        "tree canopy",
        "woodland",
        "woods",
        "dense vegetation",
        "forested area",
        "green canopy",
        "wooded region",
        "timberland",
    ],
    "agriculture": [
        "agricultural field",
        "agricultural fields",
        "farmland",
        "cropland",
        "cultivated land",
        "cultivated field",
        "crop field",
        "farm plot",
        "farm plots",
        "paddy field",
        "irrigated farmland",
        "planted field",
        "arable land",
    ],
    "barren": [
        "barren land",
        "bare soil",
        "exposed earth",
        "bare ground",
        "uncultivated soil",
        "dirt area",
        "sand and soil",
        "sparse ground",
    ],
    "vehicle": [
        "vehicle",
        "vehicles",
        "car",
        "cars",
        "truck",
        "parked cars",
    ],
}

CATEGORY_SYNONYMS["neg_road"] = CATEGORY_SYNONYMS["road"]
CATEGORY_SYNONYMS["neg_river"] = CATEGORY_SYNONYMS["river"]
CATEGORY_SYNONYMS["neg_water"] = CATEGORY_SYNONYMS["water"]
CATEGORY_SYNONYMS["neg_building"] = CATEGORY_SYNONYMS["building"]
CATEGORY_SYNONYMS["neg_agriculture"] = CATEGORY_SYNONYMS["agriculture"]
CATEGORY_SYNONYMS["neg_forest"] = CATEGORY_SYNONYMS["forest"]

# Template styles across bare, imperative, positional, QA, and verbose registers
PROMPT_STYLES: Sequence[str] = (
    "{p}",
    "the {p}",
    "{p} in this image",
    "{p} in the satellite image",
    "segment {p}",
    "segment all {p}",
    "segment all {p} in this satellite image",
    "highlight {p}",
    "highlight all {p} across the scene",
    "identify {p} and their exact boundaries",
    "find every {p} visible in the aerial view",
    "extract the pixel mask of {p}",
    "outline {p} precisely",
    "detect {p} in the remote sensing image",
    "mark {p} with sharp edges",
    "delineate {p}",
    "can you segment {p}",
    "where are {p} located in this image",
    "show me all {p}",
    "please carefully locate and segment all visible {p} in this satellite image",
)


class QueryPromptAugmentor:
    """Generates varied, natural phrasings for training queries so arbitrary prompts generalize."""

    def __init__(self, prob: float = 0.75, seed: int = 42) -> None:
        self.prob = prob
        self.rng = np.random.default_rng(seed)

    def __call__(self, query: str, category: str = "unknown") -> str:
        raw = str(query).strip()
        if not raw or self.rng.random() >= self.prob:
            return raw

        cat_key = str(category or "").lower().strip()
        syns = CATEGORY_SYNONYMS.get(cat_key)

        if syns and self.rng.random() < 0.7:
            phrase = str(self.rng.choice(syns))
        else:
            # Keep referring expression or original core phrase intact (critical for RefSegRS)
            phrase = canonical_core(raw) if self.rng.random() < 0.75 else raw.rstrip(".!?")

        style = str(self.rng.choice(PROMPT_STYLES))
        out = style.format(p=phrase).strip()
        out = re.sub(r"\s+", " ", out)
        # Preserve mixed casing invariance (lowercase vs sentence case)
        if self.rng.random() < 0.35:
            out = out.lower()
        elif self.rng.random() < 0.5 and out:
            out = out[0].upper() + out[1:]
        return out
