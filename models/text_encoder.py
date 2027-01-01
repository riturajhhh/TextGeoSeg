"""Natural-language text encoder for geographical segmentation queries."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, CLIPTextModel, CLIPTokenizer


@dataclass
class TextFeatures:
    """Projected token-level and pooled sentence embeddings for a batch of queries."""

    token_embeddings: torch.Tensor  # (B, L, D)
    attention_mask: torch.Tensor  # (B, L), 1 for valid tokens, 0 for padding
    sentence_embedding: torch.Tensor  # (B, D), L2-normalized


class TextEncoder(nn.Module):
    """Encodes natural-language geographical descriptions into semantic embeddings.

    Produces both token-level representations (for spatial cross-attention) and
    a pooled L2-normalized query vector (for FiLM conditioning and contrastive alignment).
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        out_dim: int = 256,
        freeze: bool = True,
        max_length: int = 48,
        local_files_only: bool = True,
        encoder_type: str = "auto",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.out_dim = out_dim
        self.max_length = max_length
        self.encoder_type = encoder_type.lower()

        is_clip = self.encoder_type == "clip" or (
            self.encoder_type == "auto" and "clip" in model_name.lower()
        )
        self.is_clip = is_clip

        allow_online_fallback = os.environ.get("HF_HUB_OFFLINE", "0") != "1"

        def _load_hf(cls: Any):
            try:
                return cls.from_pretrained(model_name, local_files_only=local_files_only)
            except OSError:
                if local_files_only and allow_online_fallback:
                    return cls.from_pretrained(model_name, local_files_only=False)
                raise

        if is_clip:
            self.tokenizer = _load_hf(CLIPTokenizer)
            self.encoder = _load_hf(CLIPTextModel)
        else:
            self.tokenizer = _load_hf(AutoTokenizer)
            self.encoder = _load_hf(AutoModel)
        hidden_size = int(self.encoder.config.hidden_size)

        self.token_proj = nn.Sequential(
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.sentence_proj = nn.Sequential(
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
        )

        if freeze:
            self.set_frozen(True)

    def set_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze pretrained language backbone weights."""
        for param in self.encoder.parameters():
            param.requires_grad = not frozen

    def tokenize(
        self, queries: Sequence[str], device: Optional[torch.device] = None
    ) -> dict[str, torch.Tensor]:
        """Tokenize a batch of query strings."""
        encoded = self.tokenizer(
            list(queries),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if device is not None:
            encoded = {k: v.to(device) for k, v in encoded.items()}
        return encoded

    @staticmethod
    def _mean_pool(
        last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> TextFeatures:
        """Encode pre-tokenized inputs into projected token and sentence features."""
        encoder_frozen = not any(p.requires_grad for p in self.encoder.parameters())
        if encoder_frozen:
            with torch.no_grad():
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state.detach()
        else:
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state

        pooled = self._mean_pool(hidden, attention_mask)
        token_emb = self.token_proj(hidden)
        sent_emb = F.normalize(self.sentence_proj(pooled), dim=-1)

        return TextFeatures(
            token_embeddings=token_emb,
            attention_mask=attention_mask,
            sentence_embedding=sent_emb,
        )

    def encode_queries(
        self, queries: List[str] | Sequence[str], device: torch.device
    ) -> TextFeatures:
        """Tokenize and encode raw query strings on the target device."""
        tokens = self.tokenize(queries, device=device)
        return self.forward(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        )
