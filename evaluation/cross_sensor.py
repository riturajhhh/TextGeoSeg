"""Cross-sensor evaluation across Optical-only, SAR-only, and Paired Optical+SAR modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.paired_sensor_dataset import PairedSensorTripletDataset
from datasets.triplet_dataset import load_triplet_manifest, split_manifest_by_region
from evaluation.metrics import MetricTracker
from models.textgeoseg import TextGeoSeg


@torch.no_grad()
def evaluate_cross_sensor_modes(
    model: TextGeoSeg,
    records: list,
    cfg: Dict[str, Any],
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Evaluate paired scenes under optical-only, sar-only, and optical+sar inference."""
    model.eval()
    paired_recs = [r for r in records if r.sar_path]
    if not paired_recs:
        raise ValueError("No paired optical-SAR records found in selected split.")

    image_size = int(cfg.get("training", {}).get("image_size", 256))
    batch_size = int(cfg.get("training", {}).get("batch_size", 4))
    ds = PairedSensorTripletDataset(paired_recs, image_size=image_size, augmentor=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    modes: List[str] = ["optical_only", "optical_sar", "sar_only"]
    if not getattr(model, "use_sensor_adaptation", False):
        modes = ["optical_only"]

    results: Dict[str, Any] = {"num_paired_samples": len(paired_recs), "modes": {}}
    for mode in modes:
        tracker = MetricTracker()
        alpha_opt_vals: List[float] = []
        alpha_sar_vals: List[float] = []

        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            queries = list(batch["query"])
            rgb_01 = batch["rgb_01"].to(device) if "rgb_01" in batch else None
            extra_bands = batch["extra_bands"].to(device) if "extra_bands" in batch else None
            band_mask = batch["band_mask"].to(device) if "band_mask" in batch else None
            sar = batch["sar"].to(device) if "sar" in batch else None
            sar_band_mask = batch["sar_band_mask"].to(device) if "sar_band_mask" in batch else None

            bsz = images.shape[0]
            if mode == "optical_only":
                use_img, use_sar = images, None
                h_opt = torch.ones(bsz, device=device)
                h_sar = torch.zeros(bsz, device=device)
            elif mode == "sar_only":
                use_img, use_sar = None, sar
                h_opt = torch.zeros(bsz, device=device)
                h_sar = torch.ones(bsz, device=device)
            else:
                use_img, use_sar = images, sar
                h_opt = torch.ones(bsz, device=device)
                h_sar = torch.ones(bsz, device=device)

            use_gl = bool(getattr(model, "use_global_local", False)) and use_img is not None
            global_ctx = model.encode_global_context(use_img) if use_gl else None
            tile_coords = (
                torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=device, dtype=images.dtype).expand(bsz, 4)
                if use_gl
                else None
            )

            out = model(
                use_img,
                queries=queries,
                rgb_01=rgb_01 if use_img is not None else None,
                extra_bands=extra_bands if use_img is not None else None,
                band_mask=band_mask if use_img is not None else None,
                global_ctx=global_ctx,
                tile_coords=tile_coords,
                sar=use_sar,
                sar_band_mask=sar_band_mask if use_sar is not None else None,
                has_optical=h_opt,
                has_sar=h_sar,
            )
            if out.modality_weights is not None:
                alpha_opt_vals.append(float(out.modality_weights[0].mean().item()))
                alpha_sar_vals.append(float(out.modality_weights[1].mean().item()))

            probs = out.probs.squeeze(1).cpu().numpy()
            gts = masks.squeeze(1).cpu().numpy()
            for i in range(probs.shape[0]):
                tracker.update(probs[i], gts[i], threshold=threshold)

        summary = dict(tracker.summary().get("overall", {}))
        if alpha_opt_vals:
            summary["mean_alpha_optical"] = float(sum(alpha_opt_vals) / len(alpha_opt_vals))
            summary["mean_alpha_sar"] = float(sum(alpha_sar_vals) / len(alpha_sar_vals))
        results["modes"][mode] = summary

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-sensor Optical/SAR benchmark.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = TextGeoSeg.from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    records = load_triplet_manifest(args.manifest)
    train_rec, val_rec, test_rec = split_manifest_by_region(records, seed=int(cfg.get("seed", 42)))
    selected = val_rec if args.split == "val" else (test_rec if test_rec else val_rec)
    res = evaluate_cross_sensor_modes(model, selected, cfg=cfg, device=device)
    res["checkpoint"] = args.checkpoint
    res["split"] = args.split
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
