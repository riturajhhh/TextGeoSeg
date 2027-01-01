"""M4: TPT-style label-free soft-prompt tuning on the frozen MiniLM text encoder.

A tiny number of learnable soft-prompt vectors (``M x hidden_size``, ~3k floats
for M=8) are either prepended to the token embeddings of the query
(``param_mode="prefix"``) or added as a zero-initialised residual to its first
M token embeddings (``param_mode="additive"``, exactly baseline-equivalent at
step 0). The prompt is optimised for a few Adam steps on the *unlabelled*
target tile(s) with a TPT-style objective:

    L = entropy(confident pixels of the original view)
        + w_cons * MSE(prob(original view), prob(hflipped view))

Every model parameter stays frozen (``requires_grad=False``); only the soft
prompt receives gradients. The prompt is temporary - it is created for the
batch being adapted and discarded afterwards, so the trained model is never
modified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from adaptation.forward_utils import apply_view_to_inputs, forward_probs
from adaptation.view_voting import invert_view
from models.text_encoder import TextEncoder, TextFeatures


@dataclass
class TPTConfig:
    prompt_len: int = 8
    steps: int = 1
    lr: float = 0.01
    rho: float = 0.5          # fraction of lowest-entropy pixels used for the entropy term
    w_cons: float = 1.0       # weight of the view-consistency term
    w_ent: float = 1.0        # weight of the entropy term
    init_phrase: str = "a satellite image showing"
    init_seed: Optional[int] = None  # if set, random init (for ablations)
    # "prefix": prepend M soft tokens before the query tokens (classic TPT init
    #           is shifted relative to the trained text space - see plan §9.5).
    # "additive": zero-initialised residual added to the first M query token
    #           embeddings; exactly equivalent to the baseline model at step 0.
    param_mode: str = "prefix"


def _init_soft_prompt(text_encoder: TextEncoder, cfg: TPTConfig) -> torch.Tensor:
    """Initialise soft prompt (zero for additive mode, phrase embeddings for prefix mode)."""
    emb_layer = text_encoder.encoder.get_input_embeddings()
    m = int(cfg.prompt_len)
    if cfg.param_mode == "additive":
        return torch.zeros(m, int(emb_layer.embedding_dim), device=emb_layer.weight.device)
    if cfg.init_seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(int(cfg.init_seed))
        dim = int(emb_layer.embedding_dim)
        return torch.randn(m, dim, generator=gen).to(emb_layer.weight.device) * 0.02
    with torch.no_grad():
        ids = text_encoder.tokenizer(cfg.init_phrase, add_special_tokens=False, return_tensors="pt")["input_ids"]
        ids = ids[:, :m]
        emb = emb_layer(ids.to(emb_layer.weight.device))[0]  # (<=m, D)
        if emb.shape[0] < m:
            pad = emb[-1:].expand(m - emb.shape[0], -1)
            emb = torch.cat([emb, pad], dim=0)
    return emb.detach().clone()


def encode_with_soft_prompt(
    text_encoder: TextEncoder,
    queries: Sequence[str],
    soft_prompt: torch.Tensor,
    device: torch.device,
    param_mode: str = "prefix",
) -> TextFeatures:
    """Re-implementation of ``TextEncoder.forward`` with soft-prompt parameters.

    ``param_mode="prefix"`` prepends M soft tokens; ``param_mode="additive"``
    adds the M soft vectors to the first M query token embeddings (zero at
    initialisation, so the model starts exactly at its trained behaviour).
    Unlike ``TextEncoder.forward`` this path never wraps the transformer in
    ``torch.no_grad()`` so gradients flow back to ``soft_prompt``.
    """
    tokens = text_encoder.tokenize(list(queries), device=device)
    input_ids = tokens["input_ids"]
    attn = tokens["attention_mask"]
    emb_layer = text_encoder.encoder.get_input_embeddings()
    with torch.no_grad():
        base = emb_layer(input_ids)  # (B, L, H)
    b = base.shape[0]
    m = soft_prompt.shape[0]
    if param_mode == "additive":
        k = min(m, base.shape[1])
        inputs_embeds = torch.cat(
            [base[:, :k, :] + soft_prompt[:k].unsqueeze(0), base[:, k:, :]], dim=1
        )
        attention_mask = attn
        outputs = text_encoder.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        pooled = text_encoder._mean_pool(hidden, attention_mask)
        token_emb = text_encoder.token_proj(hidden)
        sent_emb = F.normalize(text_encoder.sentence_proj(pooled), dim=-1)
        return TextFeatures(token_embeddings=token_emb, attention_mask=attention_mask, sentence_embedding=sent_emb)
    sp = soft_prompt.unsqueeze(0).expand(b, -1, -1)
    inputs_embeds = torch.cat([sp, base], dim=1)
    pad = torch.ones(b, m, dtype=attn.dtype, device=attn.device)
    attention_mask = torch.cat([pad, attn], dim=1)
    outputs = text_encoder.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    hidden = outputs.last_hidden_state
    pooled = text_encoder._mean_pool(hidden, attention_mask)
    token_emb = text_encoder.token_proj(hidden)
    sent_emb = F.normalize(text_encoder.sentence_proj(pooled), dim=-1)
    return TextFeatures(token_embeddings=token_emb, attention_mask=attention_mask, sentence_embedding=sent_emb)


def _tpt_loss(
    probs_id: torch.Tensor,
    probs_flip: torch.Tensor,
    rho: float,
    w_cons: float,
    w_ent: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    p = probs_id.clamp(1e-6, 1.0 - 1e-6)
    ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))  # (B,1,H,W), nats
    flat = ent.detach().flatten()
    if rho < 1.0:
        k = max(1, int(round(rho * flat.numel())))
        thr = torch.topk(flat, k, largest=False).values[-1]
        sel = ent <= thr
        ent_loss = ent[sel].mean()
    else:
        ent_loss = ent.mean()
    cons = F.mse_loss(probs_flip, probs_id)
    loss = w_ent * ent_loss + w_cons * cons
    return loss, {"ent": float(ent_loss.detach()), "cons": float(cons.detach()), "total": float(loss.detach())}


def adapt_prompt_on_batch(
    model,
    inputs: Dict[str, Any],
    queries: Sequence[str],
    device: torch.device,
    cfg: TPTConfig,
    cons_views: Sequence[str] = ("identity", "hflip"),
) -> Tuple[TextFeatures, Dict[str, Any]]:
    """Optimise a temporary soft prompt on one unlabeled target batch.

    Returns the adapted ``TextFeatures`` for the batch (detached, ready for
    prediction) and a small diagnostics dict.
    """
    model.eval()
    te: TextEncoder = model.text_encoder
    for p in model.parameters():
        p.requires_grad_(False)

    soft = _init_soft_prompt(te, cfg).to(device).requires_grad_(True)
    opt = torch.optim.Adam([soft], lr=float(cfg.lr))
    losses: List[float] = []

    for _ in range(max(1, int(cfg.steps))):
        opt.zero_grad(set_to_none=True)
        feats = encode_with_soft_prompt(te, queries, soft, device, param_mode=cfg.param_mode)
        base_probs = forward_probs(model, inputs, feats, device)
        loss: Optional[torch.Tensor] = None
        for view in cons_views[1:]:
            view_probs = forward_probs(model, apply_view_to_inputs(inputs, view), feats, device)
            view_probs = invert_view(view_probs, view)
            term, parts = _tpt_loss(base_probs, view_probs, cfg.rho, cfg.w_cons, cfg.w_ent)
            loss = term if loss is None else loss + term
        if loss is None:
            loss, _ = _tpt_loss(base_probs, base_probs.detach(), cfg.rho, cfg.w_cons, cfg.w_ent)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([soft], 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))

    with torch.no_grad():
        adapted = encode_with_soft_prompt(te, queries, soft.detach(), device, param_mode=cfg.param_mode)
    te_params = sum(p.numel() for p in te.parameters() if p.requires_grad)
    info = {
        "tpt_steps": int(cfg.steps),
        "tpt_lr": float(cfg.lr),
        "tpt_param_mode": str(cfg.param_mode),
        "tpt_prompt_len": int(cfg.prompt_len),
        "tpt_rho": float(cfg.rho),
        "tpt_w_cons": float(cfg.w_cons),
        "tpt_w_ent": float(cfg.w_ent),
        "tpt_losses": losses,
        "trainable_params": int(soft.numel()),
        "text_encoder_trainable_params_after": int(te_params),
    }
    return adapted, info
