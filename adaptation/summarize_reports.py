"""Print a compact comparison table for TTA evaluation reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def show(path: Path, label: str) -> None:
    r = json.loads(path.read_text(encoding="utf-8"))
    o = r["overall"]["overall"]
    print(
        f"{label:22s} n={r.get('num_samples', 0):5d} "
        f"IoU={o['iou']:.4f} Dice={o['dice']:.4f} BF1={o['boundary_f1']:.4f} "
        f"BIoU={o['boundary_iou']:.4f} P={o['precision']:.4f} R={o['recall']:.4f} "
        f"ms={r.get('mean_inference_ms_per_image', 0.0):.1f}"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        root = Path(__file__).resolve().parents[1] / "evaluation" / "reports"
        for p in sorted(root.glob("tta_*.json")):
            try:
                show(p, p.stem)
            except Exception as exc:  # pragma: no cover
                print(f"skip {p.name}: {exc}")
    else:
        for a in args:
            p = Path(a)
            show(p, p.stem)
