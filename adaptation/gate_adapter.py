"""M3: test-time calibration of the text-conditioned sensor fusion gate.

The trained ``TextConditionedSensorFusion`` computes ``alpha_opt, alpha_sar``
per tile from a small gate MLP and keeps them frozen at inference. Here the
gate logits get two tiny test-time parameters - a per-modality bias and a
global log-temperature - which are optimised label-free on the target tiles.
Everything else in the model stays frozen.

Two label-free objectives are supported:

- ``entropy``: mean binary entropy of the predicted mask (sharper masks).
  Empirically this drifts toward over-weighting the easier modality (SAR) and
  can *lower* IoU on fused optical+SAR tiles - see plan section 9.6.
- ``consistency``: MSE between the fused mask and its horizontal-flip view.
  This rewards agreement between the two views instead of sharpness, so it
  cannot collapse to an all-foreground/all-background degenerate solution.

Parameters: 2 (bias) + 1 (log_scale) = 3 scalars. No weights are modified.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.sensor_adaptation.sensor_fusion import TextConditionedSensorFusion


class AdaptedSensorFusion(TextConditionedSensorFusion):
    """Drop-in replacement for ``TextConditionedSensorFusion`` with tunable gate bias/scale."""

    def __init__(self, base: TextConditionedSensorFusion, bias: Optional[torch.Tensor] = None, log_scale: float = 0.0) -> None:
        nn.Module.__init__(self)
        # Share the trained gate MLP (no copy of weights).
        self.gate_mlp = base.gate_mlp
        device = next(base.parameters()).device
        self.bias = nn.Parameter(torch.zeros(2, device=device) if bias is None else bias.detach().clone().to(device))
        self.log_scale = nn.Parameter(torch.tensor(float(log_scale), device=device))

    def _compute_alphas(
        self,
        text_vec: torch.Tensor,
        opt_feats: Optional[List[torch.Tensor]],
        sar_feats: Optional[List[torch.Tensor]],
        has_optical: Optional[torch.Tensor],
        has_sar: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b = text_vec.shape[0]
        device = text_vec.device
        dtype = text_vec.dtype
        if opt_feats is None and sar_feats is None:
            raise ValueError("At least one sensor modality (optical or SAR) must be provided.")

        opt_vec = (
            opt_feats[2].mean(dim=(-2, -1))
            if opt_feats is not None
            else torch.zeros((b, text_vec.shape[1]), device=device, dtype=dtype)
        )
        sar_vec = (
            sar_feats[2].mean(dim=(-2, -1))
            if sar_feats is not None
            else torch.zeros((b, text_vec.shape[1]), device=device, dtype=dtype)
        )
        raw_logits = self.gate_mlp(torch.cat([text_vec, opt_vec, sar_vec], dim=-1))
        logits = raw_logits * self.log_scale.exp() + self.bias.to(dtype=dtype)

        opt_avail = (
            has_optical.bool()
            if has_optical is not None
            else torch.full((b,), opt_feats is not None, device=device, dtype=torch.bool)
        )
        sar_avail = (
            has_sar.bool()
            if has_sar is not None
            else torch.full((b,), sar_feats is not None, device=device, dtype=torch.bool)
        )
        avail = torch.stack([opt_avail, sar_avail], dim=-1)
        if not bool(avail.any(dim=-1).all()):
            raise ValueError("Every sample in batch must have at least one available modality.")
        masked_logits = logits.masked_fill(~avail, -1e4)
        alphas = torch.softmax(masked_logits, dim=-1)
        return alphas[:, 0].view(b, 1, 1, 1), alphas[:, 1].view(b, 1, 1, 1)


@contextmanager
def install_gate_adapter(model, bias: Optional[torch.Tensor] = None, log_scale: float = 0.0) -> Iterator[Optional[AdaptedSensorFusion]]:
    """Temporarily swap ``model.sensor_fusion`` with an :class:`AdaptedSensorFusion`."""
    base = getattr(model, "sensor_fusion", None)
    if base is None:
        yield None
        return
    adapter = AdaptedSensorFusion(base, bias=bias, log_scale=log_scale)
    was_training = model.training
    model.sensor_fusion = adapter
    try:
        yield adapter
    finally:
        model.sensor_fusion = base
        if was_training:
            model.train()


def binary_entropy(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mean per-pixel binary entropy of sigmoid probabilities (lower = sharper)."""
    p = probs.clamp(eps, 1.0 - eps)
    ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
    return ent.mean()


def flip_consistency(probs_id: torch.Tensor, probs_flip: torch.Tensor) -> torch.Tensor:
    """MSE between the fused mask and its aligned horizontal-flip view (lower = more consistent)."""
    return F.mse_loss(probs_flip, probs_id)


GATE_OBJECTIVES = ("entropy", "consistency")


def optimise_gate_on_batch(
    model,
    adapter: AdaptedSensorFusion,
    forward_fn,
    steps: int = 5,
    lr: float = 0.05,
    max_abs_bias: float = 3.0,
    verbose: bool = False,
    objective: str = "entropy",
    view_forward_fn=None,
) -> List[float]:
    """Run ``steps`` Adam updates on the adapter's 3 parameters.

    ``forward_fn()`` must run the full model forward with the current adapter
    and return the probability map tensor (B, 1, H, W).

    ``objective`` selects the label-free loss:

    - ``"entropy"``: mean binary entropy of ``forward_fn()``.
    - ``"consistency"``: MSE between ``forward_fn()`` and
      ``view_forward_fn()`` (a flipped view of the same batch, already
      un-flipped back to the identity orientation). ``view_forward_fn`` is
      required for this objective.
    """
    if objective not in GATE_OBJECTIVES:
        raise ValueError(f"Unknown gate objective: {objective!r} (expected one of {GATE_OBJECTIVES})")
    if objective == "consistency" and view_forward_fn is None:
        raise ValueError("gate objective 'consistency' requires view_forward_fn")
    # Disable gradients on every parameter except the adapter scalars.
    for p in model.parameters():
        p.requires_grad_(False)
    adapter.bias.requires_grad_(True)
    adapter.log_scale.requires_grad_(True)

    opt = torch.optim.Adam([adapter.bias, adapter.log_scale], lr=lr)
    losses: List[float] = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        probs = forward_fn()
        if objective == "consistency":
            loss = flip_consistency(probs, view_forward_fn())
        else:
            loss = binary_entropy(probs)
        loss.backward()
        opt.step()
        with torch.no_grad():
            adapter.bias.clamp_(-max_abs_bias, max_abs_bias)
            adapter.log_scale.clamp_(-1.6, 1.6)
        losses.append(float(loss.detach().item()))
        if verbose:
            print(f"  gate step {step + 1}/{steps} loss={losses[-1]:.5f} bias={adapter.bias.detach().tolist()} scale={float(adapter.log_scale.exp()):.3f}", flush=True)
    adapter.bias.requires_grad_(False)
    adapter.log_scale.requires_grad_(False)
    return losses
