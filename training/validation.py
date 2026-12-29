"""Validation loop for TextGeoSeg."""

from __future__ import annotations

import time
from typing import Dict

import torch
from torch.utils.data import DataLoader

from evaluation.metrics import MetricTracker
from models.textgeoseg import TextGeoSeg
from training.losses import TextGeoSegLoss


@torch.no_grad()
def evaluate_model(
    model: TextGeoSeg,
    dataloader: DataLoader,
    criterion: TextGeoSegLoss,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Run validation pass and return average losses, metrics, and inference time."""
    model.eval()
    tracker = MetricTracker()
    total_loss = 0.0
    num_batches = 0
    total_infer_sec = 0.0
    total_samples = 0

    for batch in dataloader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        queries = list(batch["query"])
        categories = batch.get("category", ["unknown"] * len(queries))
        rgb_01 = batch["rgb_01"].to(device) if "rgb_01" in batch else None
        extra_bands = batch["extra_bands"].to(device) if "extra_bands" in batch else None
        band_mask = batch["band_mask"].to(device) if "band_mask" in batch else None
        sar = batch["sar"].to(device) if "sar" in batch else None
        sar_band_mask = batch["sar_band_mask"].to(device) if "sar_band_mask" in batch else None
        has_optical = batch["has_optical"].to(device) if "has_optical" in batch else None
        has_sar = batch["has_sar"].to(device) if "has_sar" in batch else None

        use_gl = bool(getattr(model, "use_global_local", False))
        has_valid_opt = (
            images is not None and (has_optical is None or bool((has_optical > 0).any()))
        )
        global_ctx = model.encode_global_context(images) if (use_gl and has_valid_opt) else None
        tile_coords = (
            torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=images.dtype).expand(
                images.shape[0], 4
            )
            if (use_gl and has_valid_opt)
            else None
        )

        t0 = time.perf_counter()
        out = model(
            images,
            queries=queries,
            rgb_01=rgb_01,
            extra_bands=extra_bands,
            band_mask=band_mask,
            global_ctx=global_ctx,
            tile_coords=tile_coords,
            sar=sar,
            sar_band_mask=sar_band_mask,
            has_optical=has_optical,
            has_sar=has_sar,
        )
        total_infer_sec += time.perf_counter() - t0
        total_samples += images.shape[0]

        pair_valid = (
            (has_optical > 0) & (has_sar > 0)
            if (has_optical is not None and has_sar is not None)
            else None
        )
        loss_dict = criterion(
            out.logits,
            masks,
            pixel_embeddings=out.pixel_embeddings,
            text_embedding=out.text_embedding,
            spatial_attn_map=out.spatial_attn_map,
            sim_logits=out.sim_logits,
            opt_sensor_embedding=out.opt_sensor_embedding,
            sar_sensor_embedding=out.sar_sensor_embedding,
            pair_valid_mask=pair_valid,
        )
        total_loss += float(loss_dict["loss"].item())
        num_batches += 1

        probs_np = out.probs.squeeze(1).cpu().numpy()
        masks_np = masks.squeeze(1).cpu().numpy()
        for idx in range(probs_np.shape[0]):
            cat = str(categories[idx]) if categories is not None else None
            tracker.update(probs_np[idx], masks_np[idx], threshold=threshold, category=cat)

    summary = tracker.summary()
    overall = dict(summary.get("overall", {}))
    overall["val_loss"] = total_loss / max(1, num_batches)
    overall["ms_per_image"] = 1000.0 * total_infer_sec / max(1, total_samples)
    summary["overall"] = overall
    return summary
