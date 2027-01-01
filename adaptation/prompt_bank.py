"""M1: label-free query paraphrase bank and text-feature ensembling.

No optimisation and no extra parameters: a user query is rewritten with a small
set of generic referring-expression templates and the resulting text features
are either (a) combined into a single ``TextFeatures`` object (single forward)
or (b) used to average the predicted probability maps (K forwards).
"""

from __future__ import annotations

import re
from typing import List, Sequence

import torch
import torch.nn.functional as F

from models.text_encoder import TextFeatures

# Generic templates only; they never inject class names or dataset-specific
# vocabulary beyond the user's own query.
DEFAULT_TEMPLATES = (
    "{q}",
    "segment {q}",
    "the {q} in this satellite image",
    "highlight all {q}",
)

# Register-preserving variants: RefSegRS-style training queries are bare noun
# phrases, so these keep the same nominal register (no imperative verbs).
REGISTER_TEMPLATES = (
    "{q}",
    "the {q}",
    "{q} in the satellite image",
    "the {q} in the satellite image",
)

# "canonical" strips instruction-style wrapping back to the bare noun phrase
# (the register RefSegRS was trained on) before applying the register templates.
TEMPLATE_SETS = {
    "generic": DEFAULT_TEMPLATES,
    "register": REGISTER_TEMPLATES,
    "canonical": REGISTER_TEMPLATES,
}

_LEAD_VERBS = (
    "please ",
    "carefully ",
    "could you ",
    "can you ",
    "and ",
    "then ",
    "show me ",
    "where are ",
    "where is ",
    "segment ",
    "highlight ",
    "find ",
    "identify ",
    "outline ",
    "locate ",
    "detect ",
    "show ",
    "mark ",
    "delineate ",
    "extract ",
    "mask out ",
    "mask ",
    "every ",
    "exact boundaries of ",
    "exact edges of ",
    "the boundaries of ",
    "boundaries of ",
    "the pixel mask of ",
    "pixel mask of ",
)
_TAIL_CLAUSES = (
    " in this high-resolution remote sensing image",
    " in this remote sensing image",
    " in this satellite image",
    " in the satellite image",
    " in this aerial photo",
    " in the aerial view",
    " in this image",
    " in the image",
    " in the picture",
    " in the scene",
    " across the scene",
    " visible in the satellite image",
    " visible in the aerial view",
    " visible in the image",
    " visible in this image",
    " visible here",
    " located in this image",
    " located here",
    " and their exact boundaries",
    " with sharp edges",
    " you can see here",
    " you can see",
    " precisely",
)


def canonical_core(query: str) -> str:
    """Strip generic imperative/locative wrapping to recover the target phrase."""
    s = str(query).strip().rstrip(".!?").strip()
    changed = True
    while changed and s:
        changed = False
        low = s.lower()
        for lead in _LEAD_VERBS:
            if low.startswith(lead):
                s = s[len(lead):].strip()
                changed = True
                break
        low = s.lower()
        for tail in sorted(_TAIL_CLAUSES, key=len, reverse=True):
            if low.endswith(tail):
                s = s[: -len(tail)].strip()
                changed = True
                break
        low = s.lower()
        for article in ("all ", "the "):
            if low.startswith(article):
                s = s[len(article):].strip()
                changed = True
                break
    return s or str(query).strip()


def build_prompt_bank(
    queries: Sequence[str], templates: Sequence[str] = DEFAULT_TEMPLATES
) -> List[List[str]]:
    """Return K prompt variants for every query in ``queries`` (batch-major)."""
    bank: List[List[str]] = []
    for raw in queries:
        q = canonical_core(raw)
        variants: List[str] = []
        for tmpl in templates:
            variant = tmpl.format(q=q).strip()
            if variant and variant not in variants:
                variants.append(variant)
        bank.append(variants)
    return bank


def encode_prompt_bank(
    model,
    queries: Sequence[str],
    device: torch.device,
    templates: Sequence[str] = DEFAULT_TEMPLATES,
) -> List[TextFeatures]:
    """Encode each template column for the whole batch.

    Returns a list of ``K`` ``TextFeatures`` objects (one per template, each
    batched over the queries). Template sets may produce a different number of
    variants per query if duplicates were dropped, so we fall back to the
    template count by encoding each column explicitly.
    """
    bank = build_prompt_bank(queries, templates)
    k = max(len(v) for v in bank)
    columns: List[TextFeatures] = []
    for j in range(k):
        column = [variants[min(j, len(variants) - 1)] for variants in bank]
        columns.append(model.encode_text(column, device=device))
    return columns


def ensemble_text_features(feats: Sequence[TextFeatures]) -> TextFeatures:
    """Merge K ``TextFeatures`` (same batch) into one.

    - token embeddings are concatenated along the sequence dimension (so the
      model's cross-attention can attend to every paraphrase token);
    - sentence embeddings are mean-pooled and L2-normalised (so FiLM, sensor
      gate and text-pixel alignment see the average paraphrase direction).
    """
    if len(feats) == 1:
        return feats[0]
    batch = feats[0].sentence_embedding.shape[0]
    max_len = max(f.token_embeddings.shape[1] for f in feats)
    d = feats[0].token_embeddings.shape[2]
    device = feats[0].token_embeddings.device
    dtype = feats[0].token_embeddings.dtype

    tok_parts: List[torch.Tensor] = []
    mask_parts: List[torch.Tensor] = []
    for f in feats:
        length = f.token_embeddings.shape[1]
        if length < max_len:
            pad = torch.zeros(
                batch, max_len - length, d, device=device, dtype=dtype
            )
            tok = torch.cat([f.token_embeddings, pad], dim=1)
            mpad = torch.zeros(
                batch,
                max_len - length,
                device=f.attention_mask.device,
                dtype=f.attention_mask.dtype,
            )
            mask = torch.cat([f.attention_mask, mpad], dim=1)
        else:
            tok = f.token_embeddings
            mask = f.attention_mask
        tok_parts.append(tok)
        mask_parts.append(mask)

    token_embeddings = torch.cat(tok_parts, dim=1)
    attention_mask = torch.cat(mask_parts, dim=1)
    sentence = torch.stack([f.sentence_embedding for f in feats], dim=0).mean(dim=0)
    sentence_embedding = F.normalize(sentence, dim=-1)
    return TextFeatures(
        token_embeddings=token_embeddings,
        attention_mask=attention_mask,
        sentence_embedding=sentence_embedding,
    )
