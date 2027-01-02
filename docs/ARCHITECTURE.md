# TextGeoSeg Architecture & Tensor Flow Specification

## 1. Unified Pipeline Overview
TextGeoSeg preserves the `v4` ResNet-34 FPN/U-Net baseline and modularly layers three independently toggleable research contributions (`use_spatial_spectral`, `use_sensor_adaptation`, `use_global_local`):

```
Optical RGB (B, 3, H, W) ──► ImageEncoder (ResNet-34 FPN) ──► [P2, P3, P4, P5], [S1, S2]
  + Extra Bands (B, 3, H, W) ──► Contribution A: SpatialSpectralBranch (SpectralInputAdapter + Gated Fusion + TokenAwareSpatialAttention)
SAR VV/VH (B, 1..2, H, W) ───► Contribution B: SAREncoder (Log-dB + Dilated Speckle Blocks) ──► CrossModalSensorAlignment ──► TextConditionedSensorFusion (α_opt, α_sar)
Full Scene (B, 3, 256, 256) ─► Contribution C: GlobalSceneEncoder ──► GlobalLocalContextFusion + LocalTileFeatureEnhancer (coord_mlp + P2 refine)
Text Query ──────────────────► TextEncoder (MiniLM-L6-v2 / CLIP) ──► token_embeddings (B, L, D), sentence_embedding (B, D)
                                   │
                                   ▼
                        MultiScaleFeatureFusion (Hybrid: FiLM@4 scales + CrossAttn@P4/P5 + Cosine Gate)
                                   │
                                   ▼
                        TextConditionedDecoder (Top-Down FPN + S2/S1 Skips + Edge-Guided Boundary Head + TextPixelAlignmentHead) ──► Logits & Edge Logits (B, C, H, W)
```

---

## 2. Exact Tensor Dimensions (with `H=W=256` or `384`, `D=128`, `L<=64`)

| Component | Input Shape(s) | Output Shape(s) | Key Formulation |
|---|---|---|---|
| `ImageEncoder` | `images: (B, 3, H, W)` | `P2:(B,128,H/4,W/4)`, `P3:(B,128,H/8,W/8)`, `P4:(B,128,H/16,W/16)`, `P5:(B,128,H/32,W/32)`, skips `S1:(B,32,H,W)`, `S2:(B,64,H/2,W/2)` | ImageNet ResNet-34 backbone with lateral 1×1 projections and stride-1/2 detail stems |
| `TextEncoder` | `queries: Sequence[str]` | `token_embeddings: (B, L, 128)`, `attention_mask: (B, L)`, `sentence_embedding: (B, 128)` | `all-MiniLM-L6-v2` (384→128) or optional `CLIPTextModel`; configurable `unfreeze_top_layers` + 2-layer GELU MLP projection, L2-normalized pooled vector |
| `SpectralInputAdapter` (A2) | `rgb_01: (B, 3, H, W)`, `extra_bands: (B, 3, H, W)` (`B8,B11,B12`), `band_mask: (B, 3)` | `[S_P2, S_P3, S_P4]` matching strides `4, 8, 16` | Computes physical indices `NDWI=(G-NIR)/(G+NIR+ε)`, `MNDWI=(G-SWIR1)/(G+SWIR1+ε)`, `NDVI=(NIR-R)/(NIR+R+ε)` strictly when `band_mask` indicates valid bands; `0` otherwise |
| `GatedSpatialSpectralFusion` (A3) | `V_k, S_k: (B, 128, H_k, W_k)` | `F_k: (B, 128, H_k, W_k)` | `F_k = V_k + mask_active * σ(Conv1([V_k; S_k])) ⊙ Conv3(V_k + g ⊙ S_k)` |
| `TokenAwareSpatialAttention` (A1) | `P3: (B, 128, H/8, W/8)`, `token_embeddings: (B, L, 128)` | `P3_mod: (B, 128, H/8, W/8)`, `spatial_attn_map: (B, 1, H/8, W/8)` | Token-weighted affinity `Σ_l w_l · cos(t_l, v_ij)` concatenated with attended features into `σ(SpatialGate)` |
| `TextPixelAlignmentHead` (A1/A4) | `fused_feats[0]: (B, 128, H/4, W/4)`, `sentence_embedding: (B, 128)` | `pix_emb: (B, 128, H/4, W/4)`, `sim_logits: (B, 1, H/4, W/4)` | `sim_logits = exp(τ) * <normalize(pix_emb), normalize(t_vec)>` (`exp(τ) ≤ 50`) |
| `SAREncoder` (B1) | `sar: (B, 1..2, H, W)`, `sar_band_mask: (B, 2)` | `[P2..P5]`, skips `[S1, S2]` (exact stride parity with `ImageEncoder`) | `sign(x)*log(1+|x|)` compression -> per-sample standardization clipped `[-4,4]/4` -> parallel standard+dilated `SpeckleRobustBlock` |
| `CrossModalSensorAlignment` (B2) | Optical & SAR `[P2..P5]` | Aligned `[P2..P5]` + L2-normed `opt_emb, sar_emb: (B, 128)` | Shared semantic 1×1 residual adapters; symmetric InfoNCE contrastive loss `L_align` over paired batches |
| `TextConditionedSensorFusion` (B3) | `text_vec: (B, 128)`, `opt_feats`, `sar_feats`, `has_optical`, `has_sar` | `F_joint[k] = α_opt·F_opt[k] + α_sar·F_sar[k]`, `skips` | Masked softmax over `[opt_avail, sar_avail]` preventing collapsed or invalid missing-modality passes |
| `GlobalSceneEncoder` (C1) | Full-scene `P4, P5` | `context_tokens: (B, 64, 128)`, `global_vector: (B, 128)` | 8×8 adaptive pool with learned 2D position embeddings |
| `LocalTileFeatureEnhancer` (C2) | `local_feats`, `tile_coords: (B, 4)` | Enhanced `[P2..P5]` | Groups=4 residual conv on P2 + coordinate MLP (`[y0,x0,y1,x1]`) injected into `P4, P5` |
| `GlobalLocalContextFusion` (C3) | `local_feats`, `global_ctx` | Contextualized `[P2..P5]` | P4 local-to-global cross-attention (`gate` initialized at `0.25`) + gentle FiLM on P5 |
| `MultiScaleFeatureFusion` (v4 core) | `[P2..P5]`, `text_feats` | `fused_feats[4]`, `attn_map` | FiLM at all 4 scales + multi-head cross-attention at P4/P5 + cosine correlation gate |
| `TextConditionedDecoder` (v4 + Edge Head) | `fused_feats`, `text_feats`, `highres_skips` | `logits: (B, 1, H, W)`, `edge_logits: (B, 1, H, W)` (optional), `pixel_embeddings: (B, 128, H/4, W/4)` | Top-down FPN with S2/S1 skips + optional stride-1 `edge_branch` → `edge_head` → `edge_fuse` modulation before dense 1×1 segmentation head |

---

## 3. Loss Formulation
Training optimizes a configurable weighted objective in `training/losses.py` and `models/global_context/overlap_consistency.py`:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{bce}}\mathcal{L}_{\text{BCE}} + \lambda_{\text{dice}}\mathcal{L}_{\text{Dice}} + \lambda_{\text{focal}}\mathcal{L}_{\text{Focal}} + \lambda_{\text{bnd}}\mathcal{L}_{\text{Boundary}} + \lambda_{\text{con}}\mathcal{L}_{\text{Contrastive}} + \lambda_{\text{sp}}\mathcal{L}_{\text{Spatial}} + \lambda_{\text{sar}}\mathcal{L}_{\text{SAR-Align}} + \lambda_{\text{ov}}\mathcal{L}_{\text{Overlap}}$$

- `L_Contrastive`: Pulls foreground pixel embeddings toward the normalized query embedding and pushes background pixels away, optionally averaged with `BCE(sim_logits, target)`.
- `L_Spatial`: Supervises `TokenAwareSpatialAttention` probability map on P3 via BCE + entropy regularization.
- `L_SAR-Align`: Symmetric InfoNCE across paired `opt_sensor_embedding` and `sar_sensor_embedding` (`pair_valid_mask` skips unpaired items).
- `L_Overlap`: Enforces L1 + MSE consistency between overlapping shifted local crops conditioned on global scene context.
