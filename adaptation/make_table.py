"""Build accuracy / error result tables from saved TTA evaluation reports.

Usage: python adaptation/make_table.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "reports"


def load(name: str) -> dict:
    r = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    o = r["overall"]["overall"]
    return {
        "n": r["num_samples"],
        "iou": o["iou"],
        "dice": o["dice"],
        "bf1": o["boundary_f1"],
        "biou": o["boundary_iou"],
        "p": o["precision"],
        "r": o["recall"],
        "pix_acc": o["pixel_accuracy"],
        "ms": r.get("mean_inference_ms_per_image", 0.0),
    }


def row(label: str, m: dict, base: dict | None = None) -> str:
    iou_e = 1.0 - m["iou"]
    pix_e = 1.0 - m["pix_acc"]
    bf_e = 1.0 - m["bf1"]
    if base is None:
        di = dbf = ""
        err_i = f"{iou_e:.4f}"
        err_bf = f"{bf_e:.4f}"
        red_i = red_bf = ""
    else:
        di = f"{m['iou'] - base['iou']:+.4f}"
        dbf = f"{m['bf1'] - base['bf1']:+.4f}"
        err_i = f"{iou_e:.4f}"
        err_bf = f"{bf_e:.4f}"
        red_i = f"{100.0 * (1.0 - iou_e / (1.0 - base['iou'])):+.1f}%"
        red_bf = f"{100.0 * (1.0 - bf_e / (1.0 - base['bf1'])):+.1f}%"
    return (
        f"| {label} | {m['iou']:.4f} | {di} | {m['dice']:.4f} | {m['bf1']:.4f} | {dbf} | "
        f"{m['biou']:.4f} | {m['p']:.4f} | {m['r']:.4f} | {m['pix_acc']:.4f} | {err_i} | {err_bf} | "
        f"{pix_e:.4f} | {red_i} | {red_bf} | {m['ms']:.0f} |"
    )


HEADER = (
    "| Method | IoU | dIoU | Dice | BF1 | dBF1 | BIoU | Prec | Rec | PixelAcc | "
    "IoU err | BF1 err | Pixel err | IoUerrRed | BF1errRed | ms/img |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def table(title: str, specs: list[tuple[str, str, str | None]]) -> None:
    print(f"\n### {title}")
    print(HEADER)
    cache: dict[str, dict] = {}
    for label, name, base_name in specs:
        if name not in cache:
            cache[name] = load(name)
        base = None
        if base_name:
            if base_name not in cache:
                cache[base_name] = load(base_name)
            base = cache[base_name]
        print(row(label, cache[name], base))


if __name__ == "__main__":
    table(
        "RefSegRS official TEST split (n=1,817) - B0 vs M1 vs M2",
        [
            ("B0 (raw query)", "tta_b0_test", None),
            ("M2 flips (raw query)", "tta_m2flips_test", "tta_b0_test"),
            ("M1 register (raw query)", "tta_m1reg_test", "tta_b0_test"),
            ("B0 - instruction-wrapped query", "tta_b0instr_test", "tta_b0_test"),
            ("M1 canonical - instruction-wrapped", "tta_m1canon_instr_test", "tta_b0instr_test"),
            ("B0 - verbose-wrapped query", "tta_b0verbose_test", "tta_b0_test"),
            ("M1 canonical - verbose-wrapped", "tta_m1canon_verbose_test", "tta_b0verbose_test"),
            ("M1 canonical - verbose vs raw B0", "tta_m1canon_verbose_test", "tta_b0_test"),
        ],
    )
    table(
        "RefSegRS VAL split (n=431) - reference",
        [
            ("B0 (raw query)", "tta_b0_val", None),
            ("M2 flips (raw query)", "tta_m2flips_val", "tta_b0_val"),
            ("M1 register (raw query)", "tta_m1reg_val", "tta_b0_val"),
            ("B0 - instruction-wrapped query", "tta_b0instr_val", "tta_b0_val"),
            ("M1 canonical - instruction-wrapped", "tta_m1canon_instr_val", "tta_b0instr_val"),
            ("B0 - verbose-wrapped query", "tta_b0verbose_val", "tta_b0_val"),
            ("M1 canonical - verbose-wrapped", "tta_m1canon_verbose_val", "tta_b0verbose_val"),
        ],
    )
