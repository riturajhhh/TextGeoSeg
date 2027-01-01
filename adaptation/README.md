# Label-free test-time adaptation for TextGeoSeg

This package adds **default-off, label-free test-time adaptation** to TextGeoSeg
for text-guided dense segmentation. Nothing in the training loop, the model
classes or `evaluation/benchmark.py` is modified; the methods live in their own
package and are invoked through `adaptation/tta_eval.py`, which reuses the
repository's `MetricTracker` so metrics are identical to `evaluation/benchmark.py`.

All methods keep the model weights frozen (`eval()` + `requires_grad=False`) and
use **no labels**: only the image, the optional SAR input, and the user's text
query at test time.

## Methods

| ID | Module | What it does | Extra params / cost |
|---|---|---|---|
| **M1** | `prompt_bank.py` | Paraphrase prompt bank over the user query (4 generic or register-preserving templates), with `canonical_core()` stripping imperative / locative wrapping ("Please identify and outline the van ... in the satellite image." -> "van in the parking area"). `feat` mode concatenates token embeddings + averages sentence embeddings (one forward); `prob` mode averages probability maps over K forwards. | 0 params; `feat` ~+18% time |
| **M2** | `view_voting.py` | Test-time view voting: average probability maps over identity / hflip / vflip / hvflip (exact involutions). | 0 params; ~4x forwards |
| **M3** | `gate_adapter.py` | Test-time calibration of the text-conditioned sensor-fusion gate: 3 scalars (2 logit biases + 1 log-temperature) on top of the trained gate MLP, optimised per batch on unlabelled target tiles. Two objectives: `entropy` (mean binary entropy) and `consistency` (MSE between the fused mask and its h-flipped view). The trained fusion module is restored after each batch. | 3 scalars; 5-10 extra forwards+bwd per batch |
| **M4** | `test_time_prompt.py` | TPT-style soft prompt on the frozen MiniLM text encoder: M learnable vectors (M=8 -> 3,072 floats), either `prefix` (prepended tokens) or `additive` (zero-initialised residual on the first M query token embeddings, baseline-equivalent at step 0). Objective: confidence-selected binary entropy + flip-view MSE consistency, 1-3 Adam steps per batch, prompt discarded afterwards. | 3,072 floats; ~4x at 1 step |

`forward_utils.py` holds the shared forward helper (same call signature as
`training/validation.py`, including the global-local branch).
`summarize_reports.py`, `make_table.py` and `paired_stats.py` are analysis tools
for the JSON reports.

## CLI

Run everything from the repository root with the project venv. For offline
inference set `HF_HUB_OFFLINE=1 USE_TF=0 USE_TORCH=1`.

### Optical (RefSegRS) baseline and TTA

```bash
# B0 / M2 view voting
python adaptation/tta_eval.py --config configs/refsegrs.yaml \
  --checkpoint checkpoints/refsegrs_baseline/best.pt \
  --manifest data/refsegrs_manifest.jsonl --split test \
  --report-prefix evaluation/reports/tta_m2flips_test --views flips

# M1 query-shift robustness (E5): instruction- or verbose-wrapped queries
python adaptation/tta_eval.py --config configs/refsegrs.yaml \
  --checkpoint checkpoints/refsegrs_baseline/best.pt \
  --manifest data/refsegrs_manifest.jsonl --split test \
  --prompt-mode feat --template-set canonical --query-transform verbose \
  --report-prefix evaluation/reports/tta_m1canon_verbose_test

# M4 TPT soft prompt (additive mode; prefix mode collapses, see below)
python adaptation/tta_eval.py --config configs/refsegrs.yaml \
  --checkpoint checkpoints/refsegrs_baseline/best.pt \
  --manifest data/refsegrs_manifest.jsonl --split val --max-samples 100 \
  --tpt-steps 1 --tpt-lr 0.01 --tpt-param-mode additive \
  --report-prefix evaluation/reports/tta_m4_add1_lr01_100
```

### Multi-sensor (S1S2-Water paired tiles) with the unified A+B+C model

`data/unified_tta_manifest.jsonl` is the concatenation of
`data/s1s2_paired_manifest.jsonl` (48 train paired tiles from scenes 1,5,6,7 and
24 val paired tiles from unseen scenes 8,9) and `data/refsegrs_manifest.jsonl`
(4,420 optical records). All records carry an explicit `split` field, which
`split_manifest_by_region` honours.

```bash
# S1S2 val = 24 unseen paired water tiles; sensor-mode optical | optical_sar | sar
python adaptation/tta_eval.py --config configs/unified_all_classes.yaml \
  --checkpoint checkpoints/tta_unified/last.pt \
  --manifest data/unified_tta_manifest.jsonl --split val --subset paired \
  --sensor-mode optical_sar --per-sample \
  --report-prefix evaluation/reports/tta_ps_optical_sar

# M3 consistency gate (3 scalars, 5 Adam steps, lr 0.05, per batch)
python adaptation/tta_eval.py --config configs/unified_all_classes.yaml \
  --checkpoint checkpoints/tta_unified/last.pt \
  --manifest data/unified_tta_manifest.jsonl --split val --subset paired \
  --sensor-mode optical_sar --per-sample \
  --gate-objective consistency --gate-steps 5 --gate-lr 0.05 \
  --report-prefix evaluation/reports/tta_gate_cons5_bs8

# paired bootstrap comparison (needs --per-sample reports)
python adaptation/paired_stats.py evaluation/reports/tta_ps_optical_sar.json \
  evaluation/reports/tta_gate_cons5_bs8.json
```

`--subset {all,paired,optical}` filters the selected split to the S1S2 paired
tiles or the RefSegRS optical tiles. `--per-sample` stores per-sample metrics
in the report for paired bootstrap tests.

### Retraining the unified model on a faster machine

```bash
python training/train.py --config configs/unified_all_classes.yaml \
  --manifest data/unified_tta_manifest.jsonl --output-dir checkpoints/tta_unified
```

Recommended for the next run: oversample the 48 paired S1S2 tiles in the
training sampler (they are only 2.2% of the 2,220 training records — the current
2-epoch run leaves the 6-band optical pathway under-trained: optical-only S1S2
val IoU 0.4948 vs fused 0.7312 / SAR-only 0.7014) and train 5-6 epochs. Evaluate
`last.pt` (not a checkpoint selected on scenes 8,9) with the commands above.
The TTA package needs **no changes** for a new checkpoint: it only uses the
existing model/gate interfaces and the `sensor_adaptation.enabled` config.

## Tests

```bash
pytest tests/test_adaptation.py -q     # 7 tests
```

## Result summary (this CPU-only study, seed 42)

### RefSegRS official test split (n = 1,817), optical baseline

| Method | IoU | BF1 | BIoU | Prec | Rec |
|---|---|---|---|---|---|
| B0 raw query | 0.3280 | 0.5223 | 0.3369 | 0.4257 | 0.5670 |
| **M2 flips** | **0.3417** | **0.5385** | **0.3530** | 0.4448 | 0.5716 |
| M1 register (raw query) | 0.3221 | 0.5173 | 0.3326 | 0.4313 | 0.5556 |
| B0 instruction-wrapped | 0.3117 | 0.5060 | 0.3239 | 0.4251 | 0.5517 |
| M1 canonical, instruction-wrapped | 0.3221 | 0.5173 | 0.3326 | 0.4313 | 0.5556 |
| B0 verbose-wrapped | 0.2707 | 0.4675 | 0.2950 | 0.4183 | 0.5014 |
| M1 canonical, verbose-wrapped | 0.3221 | 0.5173 | 0.3326 | 0.4313 | 0.5556 |

Val (n = 431) replicates every ordering: B0 0.3960, M2 0.4101, M1 register
0.3887, B0-instr 0.3809, B0-verbose 0.3266, M1-canonical 0.3887.

### S1S2-Water val (24 unseen paired tiles, scenes 8,9, water only), unified A+B+C

| Method | IoU | BF1 | BIoU | Prec | Rec |
|---|---|---|---|---|---|
| optical only | 0.4948 | 0.4578 | 0.2745 | 0.9183 | 0.5258 |
| SAR only | 0.7014 | 0.4934 | 0.2996 | 0.8919 | 0.7373 |
| fused B0 | 0.7312 | 0.5480 | 0.3387 | 0.9472 | 0.7513 |
| M2 flips (fused) | 0.7338 | 0.5517 | 0.3424 | 0.9498 | 0.7531 |
| M1 generic bank (fused) | 0.7317 | 0.5516 | 0.3423 | 0.9449 | 0.7525 |
| M1 register bank (fused) | 0.7312 | 0.5478 | 0.3398 | 0.9458 | 0.7516 |
| M3 gate, entropy objective (5 steps) | 0.7227 | 0.5350 | 0.3297 | 0.9250 | 0.7490 |
| **M3 gate, consistency objective (5 steps, lr 0.05, 3 batches)** | **0.7347** | **0.5493** | **0.3406** | **0.9634** | 0.7517 |
| M3 gate, consistency objective (10 steps) | 0.7354 | 0.5498 | 0.3391 | 0.9690 | 0.7515 |
| M3 gate, consistency, 5 steps, per-tile (bs 1) | 0.7318 | 0.5465 | 0.3376 | 0.9554 | 0.7514 |

Paired bootstrap (10,000 resamples, n = 24) vs fused B0:
- consistency gate 5 steps: IoU +0.0035 [+0.0001, +0.0070] (13/11 wins/losses),
  Dice +0.0035 [+0.0003, +0.0070], precision +0.0162 [+0.0033, +0.0332],
  BF1 +0.0012 [-0.0102, +0.0113] (not significant).
- consistency gate 10 steps: IoU +0.0042 [-0.0002, +0.0089], Dice
  +0.0043 [+0.0001, +0.0090], precision +0.0218 [+0.0041, +0.0472].
- entropy gate 5 steps: IoU -0.0086 [-0.0138, -0.0041] (5/19 wins/losses).
- M2 flips: IoU +0.0026 [+0.0009, +0.0042] (18/6); BF1 +0.0037 ns.

## Negative results and caveats (important)

- **M1 in-domain is slightly negative** (test IoU -0.59, BF1 -0.50 vs raw B0):
  prompt ensembling helps only when the query is phrased away from the training
  register (+1.04 IoU on instruction-wrapped, +5.14 IoU on verbose-wrapped
  queries). It produces an identical mask (0.3221) for all three phrasings.
- **M4 TPT is negative in-domain** (100-sample val subset, B0 0.4184):
  `prefix` mode collapses (IoU 0.2767 even at lr = 0) because prepended tokens
  shift the MiniLM sentence embedding (cosine 0.34 to the trained embedding);
  `additive` mode is baseline-equivalent at lr <= 1e-3 (0.4184) but degrades at
  lr 0.01 (0.4110), 3 steps (0.3664) and lr 0.05 (0.2844) while the entropy
  loss falls - the objective drifts to under-segmentation (recall 0.666 -> 0.548).
  Kept as a default-off negative result; an anchored variant is future work.
- **M3 entropy gate is negative** on S1S2: entropy minimisation shifts the gate
  bias toward SAR (-0.24 / +0.24) and sharpens scale 1.27x while IoU drops.
  The `consistency` objective flips the sign (see table).
- **S1S2 test set has only 24 tiles**: report paired bootstrap CIs; do not read
  small deltas as significant. SAR claims are water-only (only label available).
- **Timings**: CPU wall-clock on a 16-thread Ryzen 7 5825U. Baseline ~0.25-0.64
  s/img depending on checkpoint/load; M2 ~4x; M3 consistency 5 steps ~10x
  (two forward+backward passes per step); M4 1 step ~4.2x. Timings in older
  reports were measured under concurrent CPU load.
- The unified model used here was trained for only 2 epochs on 2,220 records
  (only 48 paired S1S2 records). Its optical-only S1S2 score is far below the
  repository reference; retraining with oversampled paired tiles is the
  recommended next step before drawing cross-sensor conclusions.
