"""Reproducible training pipeline for TextGeoSeg."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.paired_sensor_dataset import PairedSensorTripletDataset
from datasets.triplet_dataset import (
    GeoTextTripletDataset,
    SyntheticGeoSmokeDataset,
    load_triplet_manifest,
    split_manifest_by_region,
)
from models.global_context.overlap_consistency import OverlapConsistencyLoss
from models.textgeoseg import TextGeoSeg
from preprocessing.augmentation import JointSegAugmentor
from preprocessing.prompt_augmentation import QueryPromptAugmentor
from training.losses import TextGeoSegLoss
from training.validation import evaluate_model


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history: List[Dict[str, float]], out_path: Path) -> None:
    """Plot training loss and validation IoU/Dice curves."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_iou = [h.get("iou", 0.0) for h in history]
    val_dice = [h.get("dice", 0.0) for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o")
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_iou, label="Val IoU", marker="o")
    axes[1].plot(epochs, val_dice, label="Val Dice", marker="s")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Segmentation Metrics")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_textgeoseg(
    cfg: Dict[str, Any],
    manifest_path: Optional[str] = None,
    smoke_test: bool = False,
    epochs_override: Optional[int] = None,
    output_dir: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    resume_from: Optional[str] = None,
) -> Dict[str, Any]:
    """Train TextGeoSeg from a manifest or run an offline smoke-test verification."""
    import time

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg.get("training", {})
    image_size = int(tcfg.get("image_size", 256))
    batch_size = int(tcfg.get("batch_size", 4))
    num_epochs = int(epochs_override or tcfg.get("num_epochs", 10))
    lr = float(tcfg.get("learning_rate", 3e-4))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
    use_amp = bool(tcfg.get("use_amp", False)) and device.type == "cuda"
    patience = int(tcfg.get("early_stopping_patience", 5))
    ckpt_dir = Path(output_dir or tcfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if smoke_test or manifest_path is None:
        train_ds = SyntheticGeoSmokeDataset(num_samples=24, image_size=image_size, seed=seed)
        val_ds = SyntheticGeoSmokeDataset(num_samples=12, image_size=image_size, seed=seed + 1000)
    else:
        records = load_triplet_manifest(manifest_path)
        train_rec, val_rec, _ = split_manifest_by_region(records, seed=seed)
        if max_train_samples is not None:
            train_rec = train_rec[:max_train_samples]
        if max_val_samples is not None:
            val_rec = val_rec[:max_val_samples]
        native_crop_prob = float(tcfg.get("native_crop_prob", 0.55))
        aug = JointSegAugmentor(
            image_size=image_size,
            native_crop_prob=native_crop_prob,
            seed=seed,
        )
        prompt_aug = (
            QueryPromptAugmentor(
                prob=float(tcfg.get("prompt_augment_prob", 0.75)),
                seed=seed,
            )
            if bool(tcfg.get("prompt_augment", False))
            else None
        )
        use_ms = bool(tcfg.get("multispectral", False))
        use_paired = bool(tcfg.get("paired_sensor", False))
        ds_cls = (
            PairedSensorTripletDataset
            if use_paired
            else (MultispectralTripletDataset if use_ms else GeoTextTripletDataset)
        )
        train_ds = ds_cls(
            train_rec, image_size=image_size, augmentor=aug, prompt_augmentor=prompt_aug
        )
        val_ds = ds_cls(val_rec, image_size=image_size, augmentor=None)

    num_workers = int(tcfg.get("num_workers", 0))
    print(
        f"Training on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"batch_size={batch_size} image_size={image_size} "
        f"prompt_augment={bool(tcfg.get('prompt_augment', False))}",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = TextGeoSeg.from_config(cfg).to(device)
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        strict_resume = bool(tcfg.get("strict_resume", True))
        missing, unexpected = model.load_state_dict(
            ckpt["model_state_dict"], strict=strict_resume
        )
        print(
            f"Resumed weights from {resume_from} (strict={strict_resume}, "
            f"missing={len(missing)}, unexpected={len(unexpected)})",
            flush=True,
        )
    icfg = cfg.get("model", {}).get("image_encoder", {})
    if icfg.get("unfreeze_top_stages", False):
        model.image_encoder.unfreeze_top_stages(
            include_layer2=bool(icfg.get("unfreeze_layer2", False))
        )
    lcfg = tcfg.get("loss", {})
    criterion = TextGeoSegLoss(
        bce_weight=float(lcfg.get("bce_weight", 1.0)),
        dice_weight=float(lcfg.get("dice_weight", 1.0)),
        focal_weight=float(lcfg.get("focal_weight", 0.0)),
        boundary_weight=float(lcfg.get("boundary_weight", 0.5)),
        contrastive_weight=float(lcfg.get("contrastive_weight", 0.1)),
        spatial_weight=float(lcfg.get("spatial_weight", 0.0)),
        sensor_align_weight=float(lcfg.get("sensor_align_weight", 0.0)),
        cldice_weight=float(lcfg.get("cldice_weight", 0.0)),
        edge_weight=float(lcfg.get("edge_weight", 0.0)),
    ).to(device)
    overlap_weight = float(lcfg.get("overlap_weight", 0.0))
    overlap_criterion = OverlapConsistencyLoss().to(device) if overlap_weight > 0.0 else None
    global_context_weight = float(
        cfg.get("model", {}).get("global_context", {}).get("context_weight", 1.0)
    )

    backbone_lr_mult = float(tcfg.get("backbone_lr_mult", 0.25))
    text_lr_mult = float(tcfg.get("text_lr_mult", 0.05))
    backbone_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith("image_encoder.backbone.")
    ]
    text_backbone_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n.startswith("text_encoder.encoder.")
    ]
    head_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad
        and not n.startswith("image_encoder.backbone.")
        and not n.startswith("text_encoder.encoder.")
    ]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})
    if text_backbone_params:
        param_groups.append({"params": text_backbone_params, "lr": lr * text_lr_mult})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, num_epochs), eta_min=lr * 0.05
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, float]] = []
    best_iou = -1.0
    no_improve = 0

    for epoch in range(1, num_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0
        total_steps = len(train_loader)
        log_interval = max(1, total_steps // 4)

        for step_idx, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            queries = list(batch["query"])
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

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(
                    images,
                    queries=queries,
                    rgb_01=rgb_01,
                    extra_bands=extra_bands,
                    band_mask=band_mask,
                    global_ctx=global_ctx,
                    tile_coords=tile_coords,
                    global_context_weight=global_context_weight,
                    sar=sar,
                    sar_band_mask=sar_band_mask,
                    has_optical=has_optical,
                    has_sar=has_sar,
                )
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
                    edge_logits=out.edge_logits,
                )
                if (
                    overlap_criterion is not None
                    and use_gl
                    and images.shape[-2] >= 128
                    and images.shape[-1] >= 128
                ):
                    k = min(2, images.shape[0])
                    h_img, w_img = images.shape[-2], images.shape[-1]
                    h_sub, w_sub = (h_img * 3) // 4, (w_img * 3) // 4
                    dy, dx = h_img // 8, w_img // 8
                    sub_opt_valid = has_optical is None or bool((has_optical[:k] > 0).any())
                    sub_ctx = model.encode_global_context(images[:k]) if sub_opt_valid else None
                    sub_coords = (
                        torch.tensor(
                            [[dy / h_img, dx / w_img, (dy + h_sub) / h_img, (dx + w_sub) / w_img]],
                            device=device,
                            dtype=images.dtype,
                        ).expand(k, 4)
                        if sub_opt_valid
                        else None
                    )
                    sub_out = model(
                        images[:k, :, dy : dy + h_sub, dx : dx + w_sub],
                        queries=queries[:k],
                        rgb_01=rgb_01[:k, :, dy : dy + h_sub, dx : dx + w_sub]
                        if rgb_01 is not None
                        else None,
                        extra_bands=extra_bands[:k, :, dy : dy + h_sub, dx : dx + w_sub]
                        if extra_bands is not None
                        else None,
                        band_mask=band_mask[:k] if band_mask is not None else None,
                        global_ctx=sub_ctx,
                        tile_coords=sub_coords,
                        global_context_weight=global_context_weight,
                        sar=sar[:k, :, dy : dy + h_sub, dx : dx + w_sub]
                        if sar is not None
                        else None,
                        sar_band_mask=sar_band_mask[:k] if sar_band_mask is not None else None,
                        has_optical=has_optical[:k] if has_optical is not None else None,
                        has_sar=has_sar[:k] if has_sar is not None else None,
                    )
                    l_ov = overlap_criterion(
                        torch.sigmoid(out.logits[:k, :, dy : dy + h_sub, dx : dx + w_sub].float()),
                        torch.sigmoid(sub_out.logits.float()),
                    )
                    loss_dict["overlap"] = l_ov.detach()
                    loss_dict["loss"] = loss_dict["loss"] + overlap_weight * l_ov

                loss = loss_dict["loss"] / grad_accum

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            step_loss_val = float(loss_dict["loss"].item())
            # Run SAR-only auxiliary forward+backward after main graph is freed to minimize peak VRAM
            del out, loss_dict, loss

            if (
                bool(getattr(model, "use_sensor_adaptation", False))
                and sar is not None
                and has_sar is not None
                and bool((has_sar > 0).any())
            ):
                sar_idx = (has_sar > 0).nonzero(as_tuple=True)[0][:2]
                sar_queries = [queries[int(i)] for i in sar_idx.tolist()]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    sar_only_out = model(
                        None,
                        queries=sar_queries,
                        sar=sar[sar_idx],
                        sar_band_mask=sar_band_mask[sar_idx]
                        if sar_band_mask is not None
                        else None,
                        has_optical=torch.zeros(len(sar_idx), device=device),
                        has_sar=torch.ones(len(sar_idx), device=device),
                    )
                    with torch.amp.autocast("cuda", enabled=False):
                        sar_logits_f = sar_only_out.logits.float()
                        sar_masks_f = masks[sar_idx].float()
                        l_sar_only = 0.75 * (
                            criterion.bce(sar_logits_f, sar_masks_f)
                            + criterion.dice(sar_logits_f, sar_masks_f)
                        )
                if torch.isfinite(l_sar_only):
                    scaler.scale(l_sar_only / grad_accum).backward()
                    step_loss_val += float(l_sar_only.item())
                del sar_only_out, l_sar_only

            if step_idx % grad_accum == 0 or step_idx == total_steps:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += step_loss_val
            steps += 1
            if step_idx % log_interval == 0 or step_idx == total_steps:
                print(
                    f"  Epoch {epoch} [{step_idx}/{total_steps}] "
                    f"avg_loss={running_loss / steps:.4f} ({time.perf_counter() - t_ep:.1f}s)",
                    flush=True,
                )

        scheduler.step()
        train_loss = running_loss / max(1, steps)
        val_summary = evaluate_model(model, val_loader, criterion, device=device)
        val_overall = val_summary["overall"]

        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "val_loss": float(val_overall["val_loss"]),
            "iou": float(val_overall.get("iou", 0.0)),
            "dice": float(val_overall.get("dice", 0.0)),
            "boundary_f1": float(val_overall.get("boundary_f1", 0.0)),
            "pixel_accuracy": float(val_overall.get("pixel_accuracy", 0.0)),
        }
        history.append(epoch_record)
        print(
            f"[Epoch {epoch}/{num_epochs}] "
            f"train_loss={train_loss:.4f} val_loss={epoch_record['val_loss']:.4f} "
            f"IoU={epoch_record['iou']:.4f} Dice={epoch_record['dice']:.4f} "
            f"BF1={epoch_record['boundary_f1']:.4f} "
            f"elapsed={time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )

        last_ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "metrics": val_overall,
        }
        torch.save(last_ckpt, ckpt_dir / "last.pt")

        if epoch_record["iou"] > best_iou:
            best_iou = epoch_record["iou"]
            no_improve = 0
            torch.save(last_ckpt, ckpt_dir / "best.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_training_curves(history, ckpt_dir / "curves.png")
    return {"history": history, "best_iou": best_iou, "checkpoint_dir": str(ckpt_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TextGeoSeg baseline model.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    train_textgeoseg(
        config,
        manifest_path=args.manifest,
        smoke_test=args.smoke_test,
        epochs_override=args.epochs,
        output_dir=args.output_dir,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        resume_from=args.resume,
    )
