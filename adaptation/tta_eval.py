"""Evaluation harness for label-free test-time adaptation methods.

Runs the same metric protocol as ``evaluation/benchmark.py`` while allowing
test-time strategies that are composed of:

- ``--prompt-mode``: ``none`` (raw query) | ``feat`` (M1, single forward with
  paraphrase-ensembled text features) | ``prob`` (M1, average probability maps
  over paraphrase forwards);
- ``--views``: ``none`` | ``flips`` (M2, average probability maps over
  identity/hflip/vflip/hvflip views);
- ``--sensor-mode``: for paired optical+SAR records, which modalities the model
  actually receives (``auto`` = whatever the record provides, ``optical``,
  ``sar``, ``optical_sar``).

Everything runs with ``torch.no_grad()``; the model weights are never changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from adaptation.prompt_bank import TEMPLATE_SETS, encode_prompt_bank, ensemble_text_features
from adaptation.view_voting import apply_view, available_views, invert_view
from datasets.multispectral_dataset import MultispectralTripletDataset
from datasets.paired_sensor_dataset import PairedSensorTripletDataset
from datasets.triplet_dataset import (
    GeoTextTripletDataset,
    load_triplet_manifest,
    split_manifest_by_region,
)
from evaluation.metrics import MetricTracker
from models.text_encoder import TextFeatures
from models.textgeoseg import TextGeoSeg


def _load_dataset(
    cfg: Dict[str, Any],
    manifest: Optional[str],
    split: str,
    max_samples: Optional[int],
    seed: int,
    subset: str = "all",
):
    image_size = int(cfg.get("training", {}).get("image_size", 256))
    tcfg = cfg.get("training", {})
    if not manifest:
        raise ValueError("--manifest is required for real evaluation; smoke-test datasets are not supported here.")
    records = load_triplet_manifest(manifest)
    _, val_rec, test_rec = split_manifest_by_region(records, seed=seed)
    selected = val_rec if split == "val" else test_rec
    subset = (subset or "all").lower()
    if subset == "paired":
        selected = [r for r in selected if getattr(r, "sensor", None) == "optical_sar"]
    elif subset == "optical":
        selected = [r for r in selected if getattr(r, "sensor", None) != "optical_sar"]
    elif subset != "all":
        raise ValueError(f"Unknown subset: {subset!r}")
    if max_samples is not None:
        selected = selected[:max_samples]
    if bool(tcfg.get("paired_sensor", False)):
        ds = PairedSensorTripletDataset(selected, image_size=image_size, augmentor=None)
    elif bool(tcfg.get("multispectral", False)):
        ds = MultispectralTripletDataset(selected, image_size=image_size, augmentor=None)
    else:
        ds = GeoTextTripletDataset(selected, image_size=image_size, augmentor=None)
    return ds, selected


def _prepare_inputs(batch: Dict[str, Any], device: torch.device, sensor_mode: str) -> Dict[str, Any]:
    """Move a batch to device and apply the requested sensor availability mask."""
    has_optical = batch["has_optical"].to(device) if "has_optical" in batch else None
    has_sar = batch["has_sar"].to(device) if "has_sar" in batch else None
    sar = batch["sar"].to(device) if "sar" in batch else None
    images = batch["image"].to(device) if "image" in batch else None

    mode = (sensor_mode or "auto").lower()
    if mode != "auto":
        if sar is None and mode in ("sar", "optical_sar"):
            raise ValueError(f"sensor_mode={mode!r} requested but the dataset has no SAR tensors.")
        b = images.shape[0] if images is not None else sar.shape[0]
        if mode == "optical":
            has_optical = torch.ones(b, device=device)
            has_sar = torch.zeros(b, device=device)
            sar = None
        elif mode == "sar":
            has_optical = torch.zeros(b, device=device)
            has_sar = torch.ones(b, device=device)
            images = None
        elif mode == "optical_sar":
            has_optical = torch.ones(b, device=device)
            has_sar = torch.ones(b, device=device)
        else:
            raise ValueError(f"Unknown sensor_mode: {mode!r}")

    return {
        "images": images,
        "rgb_01": batch["rgb_01"].to(device) if "rgb_01" in batch else None,
        "extra_bands": batch["extra_bands"].to(device) if "extra_bands" in batch else None,
        "band_mask": batch["band_mask"].to(device) if "band_mask" in batch else None,
        "sar": sar,
        "sar_band_mask": batch["sar_band_mask"].to(device) if "sar_band_mask" in batch else None,
        "has_optical": has_optical,
        "has_sar": has_sar,
    }


from adaptation.forward_utils import apply_view_to_inputs as _apply_view_to_inputs
from adaptation.forward_utils import forward_probs as _forward_probs
from adaptation.gate_adapter import GATE_OBJECTIVES, install_gate_adapter, optimise_gate_on_batch
from adaptation.test_time_prompt import TPTConfig, adapt_prompt_on_batch


def transform_queries(queries: Sequence[str], mode: str) -> List[str]:
    """Synthetic test-time query shift for the E5 robustness experiment."""
    mode = (mode or "none").lower()
    out: List[str] = []
    for raw in queries:
        q = str(raw).strip().rstrip(".")
        if mode == "none":
            out.append(q)
        elif mode == "instruction":
            out.append(f"Segment {q} in this image.")
        elif mode == "verbose":
            out.append(f"Please identify and outline the {q} visible in the satellite image.")
        else:
            raise ValueError(f"Unknown query_transform: {mode!r}")
    return out


def _build_text_features(
    model: TextGeoSeg,
    queries: Sequence[str],
    prompt_mode: str,
    device: torch.device,
    template_set: str = "generic",
) -> List[TextFeatures]:
    mode = (prompt_mode or "none").lower()
    if mode == "none":
        return [model.encode_text(list(queries), device=device)]
    templates = TEMPLATE_SETS[template_set]
    columns = encode_prompt_bank(model, list(queries), device=device, templates=templates)
    if mode == "feat":
        return [ensemble_text_features(columns)]
    if mode == "prob":
        return columns
    raise ValueError(f"Unknown prompt_mode: {prompt_mode!r}")


def evaluate_with_tta(
    model: TextGeoSeg,
    dataloader: DataLoader,
    device: torch.device,
    prompt_mode: str = "none",
    views_mode: str = "none",
    sensor_mode: str = "auto",
    template_set: str = "generic",
    query_transform: str = "none",
    threshold: float = 0.5,
    log_every: int = 20,
    tpt_cfg: Optional[TPTConfig] = None,
    gate_steps: int = 0,
    gate_lr: float = 0.05,
    gate_objective: str = "entropy",
    keep_per_sample: bool = False,
) -> Dict[str, Any]:
    """Evaluate a model on a loader with the requested test-time strategy."""
    model.eval()
    views = available_views(views_mode)
    overall = MetricTracker()
    by_query_len = MetricTracker()
    by_obj_size = MetricTracker()
    by_category = MetricTracker()
    timings_ms: List[float] = []
    tpt_infos: List[Dict[str, Any]] = []
    gate_infos: List[Dict[str, Any]] = []
    per_sample: List[Dict[str, Any]] = []
    processed = 0
    t_start = time.perf_counter()

    for b_idx, batch in enumerate(dataloader, start=1):
        queries = transform_queries(list(batch["query"]), query_transform)
        categories = list(batch.get("category", ["unknown"] * len(queries)))
        inputs = _prepare_inputs(batch, device, sensor_mode)

        t0 = time.perf_counter()
        if tpt_cfg is not None and tpt_cfg.steps > 0:
            adapted_feats, tpt_info = adapt_prompt_on_batch(model, inputs, queries, device, tpt_cfg)
            text_list = [adapted_feats]
            tpt_infos.append(tpt_info)
        else:
            with torch.no_grad():
                text_list = _build_text_features(model, queries, prompt_mode, device, template_set)
        def _predict_views() -> torch.Tensor:
            prob_acc: Optional[torch.Tensor] = None
            n_terms = 0
            for view in views:
                view_inputs = _apply_view_to_inputs(inputs, view)
                for tf in text_list:
                    p = _forward_probs(model, view_inputs, tf, device)
                    p = invert_view(p, view)
                    prob_acc = p if prob_acc is None else prob_acc + p
                    n_terms += 1
            return prob_acc / float(n_terms)

        has_sensor_fusion = getattr(model, "sensor_fusion", None) is not None
        if gate_steps > 0 and has_sensor_fusion:
            view_forward_fn = None
            if gate_objective == "consistency":
                def view_forward_fn() -> torch.Tensor:
                    p = _forward_probs(model, _apply_view_to_inputs(inputs, "hflip"), text_list[0], device)
                    return invert_view(p, "hflip")

            with install_gate_adapter(model) as adapter:
                assert adapter is not None
                gate_losses = optimise_gate_on_batch(
                    model,
                    adapter,
                    lambda: _forward_probs(model, inputs, text_list[0], device),
                    steps=gate_steps,
                    lr=gate_lr,
                    objective=gate_objective,
                    view_forward_fn=view_forward_fn,
                )
                gate_infos.append(
                    {
                        "bias": [float(v) for v in adapter.bias.detach().cpu().tolist()],
                        "scale": float(adapter.log_scale.exp().detach().cpu()),
                        "step_losses": [float(v) for v in gate_losses],
                    }
                )
                with torch.no_grad():
                    probs = _predict_views()
        else:
            with torch.no_grad():
                probs = _predict_views()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        bsz = probs.shape[0]
        timings_ms.append(elapsed_ms / max(1, bsz))

        probs_np = probs.squeeze(1).float().cpu().numpy()
        masks_np = batch["mask"].squeeze(1).numpy()
        region_ids = list(batch.get("region_id", [""] * bsz))
        for i in range(bsz):
            p = probs_np[i]
            g = masks_np[i]
            q = queries[i]
            cat = str(categories[i])
            overall.update(p, g, threshold=threshold, category=cat)
            if keep_per_sample:
                rec = dict(overall.records[-1])
                rec.update({"region_id": str(region_ids[i]), "category": cat, "query": q})
                per_sample.append(rec)
            by_category.update(p, g, threshold=threshold, category=cat)
            q_bucket = "short_query" if len(q.split()) <= 5 else "long_query"
            by_query_len.update(p, g, threshold=threshold, category=q_bucket)
            fg_ratio = float((g >= 0.5).mean())
            if fg_ratio < 0.05:
                size_bucket = "small_object"
            elif fg_ratio < 0.20:
                size_bucket = "medium_object"
            else:
                size_bucket = "large_object"
            by_obj_size.update(p, g, threshold=threshold, category=size_bucket)

        processed += bsz
        if log_every and (b_idx % log_every == 0 or b_idx == len(dataloader)):
            print(
                f"[{b_idx}/{len(dataloader)}] samples={processed} "
                f"mean_ms/img={float(np.mean(timings_ms)):.1f} "
                f"iou_so_far={float(np.mean([r['iou'] for r in overall.records])):.4f}",
                flush=True,
            )

    report = {
        "num_samples": processed,
        "method": {
            "prompt_mode": prompt_mode,
            "views_mode": views_mode,
            "sensor_mode": sensor_mode,
            "template_set": template_set,
            "query_transform": query_transform,
            "threshold": threshold,
            "extra_trainable_params": 0,
        },
        "overall": overall.summary(),
        "by_query_length": by_query_len.summary().get("by_category", {}),
        "by_object_size": by_obj_size.summary().get("by_category", {}),
        "by_category": by_category.summary().get("by_category", {}),
        "mean_inference_ms_per_image": float(np.mean(timings_ms)) if timings_ms else 0.0,
        "total_wall_time_s": float(time.perf_counter() - t_start),
    }
    if keep_per_sample:
        report["per_sample"] = per_sample
    if tpt_infos and tpt_cfg is not None:
        report["method"]["tpt"] = {
            "steps": int(tpt_cfg.steps),
            "lr": float(tpt_cfg.lr),
            "prompt_len": int(tpt_cfg.prompt_len),
            "rho": float(tpt_cfg.rho),
            "w_cons": float(tpt_cfg.w_cons),
            "w_ent": float(tpt_cfg.w_ent),
            "param_mode": str(tpt_cfg.param_mode),
            "trainable_params_per_batch": int(tpt_infos[0]["trainable_params"]),
            "text_encoder_trainable_params_after": int(
                tpt_infos[0]["text_encoder_trainable_params_after"]
            ),
            # Loss at the first pre-update step and at the last pre-update step
            # (for steps=1 both are the initial loss; quality is measured by IoU).
            "mean_first_step_loss": float(np.mean([i["tpt_losses"][0] for i in tpt_infos])),
            "mean_last_step_loss": float(np.mean([i["tpt_losses"][-1] for i in tpt_infos])),
        }
    if gate_steps > 0:
        report["method"]["gate_adapt"] = {
            "steps": int(gate_steps),
            "lr": float(gate_lr),
            "objective": str(gate_objective),
            "batches": int(len(gate_infos)),
            "trainable_params": 3,
            "per_batch": gate_infos,
        }
    return report


def _load_model(config_path: str, checkpoint_path: Optional[str], device: torch.device, seed: int):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        eval_cfg = ckpt.get("config", cfg)
        model = TextGeoSeg.from_config(eval_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        eval_cfg = cfg
        model = TextGeoSeg.from_config(cfg).to(device)
    model.eval()
    return model, eval_cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate TextGeoSeg with label-free test-time adaptation.")
    p.add_argument("--config", type=str, required=True, help="Fallback config if checkpoint has none.")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["val", "test"])
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--subset", type=str, default="all", choices=["all", "paired", "optical"])
    p.add_argument("--prompt-mode", type=str, default="none", choices=["none", "feat", "prob"])
    p.add_argument("--views", type=str, default="none", choices=["none", "flips"])
    p.add_argument("--sensor-mode", type=str, default="auto", choices=["auto", "optical", "sar", "optical_sar"])
    p.add_argument("--template-set", type=str, default="generic", choices=sorted(TEMPLATE_SETS.keys()))
    p.add_argument("--query-transform", type=str, default="none", choices=["none", "instruction", "verbose"])
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-prefix", type=str, default=None)
    p.add_argument("--per-sample", action="store_true", help="Store per-sample metrics in the report for paired tests.")
    # M4 TPT-style test-time soft prompt tuning (off when steps == 0)
    p.add_argument("--tpt-steps", type=int, default=0)
    p.add_argument("--tpt-lr", type=float, default=0.01)
    p.add_argument("--tpt-prompt-len", type=int, default=8)
    p.add_argument("--tpt-rho", type=float, default=0.5)
    p.add_argument("--tpt-w-cons", type=float, default=1.0)
    p.add_argument("--tpt-w-ent", type=float, default=1.0)
    p.add_argument("--tpt-init-seed", type=int, default=None)
    p.add_argument("--tpt-param-mode", type=str, default="prefix", choices=["prefix", "additive"])
    # M3 test-time sensor-gate calibration (requires a sensor-adaptation model; off when steps == 0)
    p.add_argument("--gate-steps", type=int, default=0)
    p.add_argument("--gate-lr", type=float, default=0.05)
    p.add_argument("--gate-objective", type=str, default="entropy", choices=list(GATE_OBJECTIVES))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = _load_model(args.config, args.checkpoint, device, args.seed)
    ds, selected = _load_dataset(cfg, args.manifest, args.split, args.max_samples, args.seed, args.subset)
    batch_size = args.batch_size or int(cfg.get("training", {}).get("batch_size", 8))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    print(
        f"Evaluating {len(selected)} {args.split} samples | prompt_mode={args.prompt_mode} "
        f"templates={args.template_set} query_transform={args.query_transform} "
        f"views={args.views} sensor_mode={args.sensor_mode} batch_size={batch_size}",
        flush=True,
    )
    tpt_cfg = None
    if args.tpt_steps > 0:
        tpt_cfg = TPTConfig(
            prompt_len=args.tpt_prompt_len,
            steps=args.tpt_steps,
            lr=args.tpt_lr,
            rho=args.tpt_rho,
            w_cons=args.tpt_w_cons,
            w_ent=args.tpt_w_ent,
            init_seed=args.tpt_init_seed,
            param_mode=args.tpt_param_mode,
        )
    report = evaluate_with_tta(
        model,
        loader,
        device=device,
        prompt_mode=args.prompt_mode,
        views_mode=args.views,
        sensor_mode=args.sensor_mode,
        template_set=args.template_set,
        query_transform=args.query_transform,
        threshold=args.threshold,
        tpt_cfg=tpt_cfg,
        gate_steps=args.gate_steps,
        gate_lr=args.gate_lr,
        gate_objective=args.gate_objective,
        keep_per_sample=args.per_sample,
    )
    report["split"] = args.split
    report["subset"] = args.subset
    report["manifest"] = args.manifest
    report["checkpoint"] = args.checkpoint
    overview = report["overall"]["overall"]
    print(
        json.dumps(
            {
                "num_samples": report["num_samples"],
                "iou": overview.get("iou"),
                "dice": overview.get("dice"),
                "boundary_f1": overview.get("boundary_f1"),
                "boundary_iou": overview.get("boundary_iou"),
                "precision": overview.get("precision"),
                "recall": overview.get("recall"),
                "mean_inference_ms_per_image": report["mean_inference_ms_per_image"],
                "total_wall_time_s": report["total_wall_time_s"],
            },
            indent=2,
        )
    )
    if args.report_prefix:
        out = Path(f"{args.report_prefix}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report: {out}")


if __name__ == "__main__":
    main()
