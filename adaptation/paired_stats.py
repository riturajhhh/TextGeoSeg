"""Paired bootstrap comparison of two TTA evaluation reports (requires --per-sample).

Usage:
    python adaptation/paired_stats.py REPORT_A.json REPORT_B.json [--metric iou] [--n-boot 10000]

Prints mean metrics of A and B, the paired difference (B - A) with a bootstrap
95% confidence interval, and win/loss/tie counts over samples. Samples are
aligned by order (same manifest/split, deterministic loader).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

METRICS = ("iou", "dice", "boundary_f1", "boundary_iou", "precision", "recall")


def _load(path: Path) -> Dict[str, np.ndarray]:
    r = json.loads(path.read_text(encoding="utf-8"))
    if "per_sample" not in r:
        raise SystemExit(f"{path} has no per_sample section; rerun tta_eval with --per-sample")
    ps = r["per_sample"]
    return {m: np.array([s[m] for s in ps], dtype=np.float64) for m in METRICS}


def compare(pa: Path, pb: Path, n_boot: int = 10000, seed: int = 0) -> None:
    a = _load(pa)
    b = _load(pb)
    n = len(a["iou"])
    if len(b["iou"]) != n:
        raise SystemExit(f"sample count mismatch: {n} vs {len(b['iou'])}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    print(f"A = {pa.name}   B = {pb.name}   n = {n}   (B - A, paired bootstrap {n_boot} resamples)")
    print(f"{'metric':14s} {'A mean':>9s} {'B mean':>9s} {'delta':>9s} {'95% CI':>21s} {'win/loss/tie':>14s}")
    for m in METRICS:
        da = a[m]
        db = b[m]
        diff = db - da
        boot = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        win = int((diff > 1e-4).sum())
        loss = int((diff < -1e-4).sum())
        tie = n - win - loss
        print(
            f"{m:14s} {da.mean():9.4f} {db.mean():9.4f} {diff.mean():+9.4f} "
            f"[{lo:+.4f}, {hi:+.4f}] {win:6d}/{loss:<4d}/{tie:<4d}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report_a")
    p.add_argument("report_b")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    compare(Path(args.report_a), Path(args.report_b), args.n_boot, args.seed)


if __name__ == "__main__":
    main()
