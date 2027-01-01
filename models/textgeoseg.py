"""End-to-end TextGeoSeg vision-language dense segmentation model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from models.feature_fusion import MultiScaleFeatureFusion
from models.global_context.context_fusion import GlobalLocalContextFusion
from models.global_context.global_encoder import GlobalContextFeatures, GlobalSceneEncoder
from models.global_context.local_encoder import LocalTileFeatureEnhancer
from models.image_encoder import ImageEncoder
from models.segmentation_decoder import TextConditionedDecoder
from models.sensor_adaptation.modality_alignment import CrossModalSensorAlignment
from models.sensor_adaptation.sar_encoder import SAREncoder
from models.sensor_adaptation.sensor_fusion import TextConditionedSensorFusion
from models.spatial_spectral.spatial_spectral_fusion import SpatialSpectralBranch
from models.spatial_spectral.text_pixel_alignment import TextPixelAlignmentHead
from models.text_encoder import TextEncoder, TextFeatures


@dataclass
class TextGeoSegOutput:
    """Structured output returned by TextGeoSeg forward pass."""

    logits: torch.Tensor  # (B, C, H, W)
    probs: torch.Tensor  # (B, C, H, W)
    pixel_embeddings: torch.Tensor  # (B, D, H/4, W/4)
    text_embedding: torch.Tensor  # (B, D)
    attention_map: Optional[torch.Tensor] = None  # (B, h, w)
    spatial_attn_map: Optional[torch.Tensor] = None  # (B, 1, H/8, W/8)
    sim_logits: Optional[torch.Tensor] = None  # (B, 1, H/4, W/4)
    opt_sensor_embedding: Optional[torch.Tensor] = None  # (B, D)
    sar_sensor_embedding: Optional[torch.Tensor] = None  # (B, D)
    modality_weights: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    edge_logits: Optional[torch.Tensor] = None  # (B, 1, H, W)


class TextGeoSeg(nn.Module):
    """Text-Guided Geospatial Dense Pixel Segmentation Architecture.

    Pipeline:
        Image -> ImageEncoder -> [P2, P3, P4, P5]
        Query -> TextEncoder -> TextFeatures
        Multi-scale visual + text -> MultiScaleFeatureFusion
        Fused features + text -> TextConditionedDecoder -> Dense pixel mask logits
    """

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained_image: bool = False,
        freeze_image_backbone: bool = False,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        text_local_files_only: bool = True,
        freeze_text_encoder: bool = True,
        text_max_length: int = 48,
        embed_dim: int = 256,
        fusion_strategy: str = "hybrid",
        num_heads: int = 8,
        dropout: float = 0.1,
        num_classes: int = 1,
        in_channels: int = 3,
        text_encoder_type: str = "auto",
        use_spatial_spectral: bool = False,
        use_spectral_adapter: bool = True,
        num_extra_bands: int = 3,
        use_global_local: bool = False,
        global_grid_size: int = 8,
        use_sensor_adaptation: bool = False,
        sar_is_db: bool = False,
        use_boundary_head: bool = False,
        text_unfreeze_top_layers: int = 0,
        text_use_mlp_proj: bool = False,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.use_spatial_spectral = use_spatial_spectral
        self.use_global_local = use_global_local
        self.use_sensor_adaptation = use_sensor_adaptation
        self.use_boundary_head = bool(use_boundary_head)

        self.image_encoder = ImageEncoder(
            backbone=backbone,
            pretrained=pretrained_image,
            freeze_backbone=freeze_image_backbone,
            out_dim=embed_dim,
            in_channels=in_channels,
        )
        self.text_encoder = TextEncoder(
            model_name=text_model_name,
            out_dim=embed_dim,
            freeze=freeze_text_encoder,
            max_length=text_max_length,
            local_files_only=text_local_files_only,
            encoder_type=text_encoder_type,
            unfreeze_top_layers=text_unfreeze_top_layers,
            use_mlp_proj=text_use_mlp_proj,
        )
        self.fusion = MultiScaleFeatureFusion(
            strategy=fusion_strategy,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            num_scales=4,
        )
        self.decoder = TextConditionedDecoder(
            embed_dim=embed_dim,
            num_classes=num_classes,
            dropout=dropout,
            use_boundary_head=self.use_boundary_head,
        )
        if self.use_spatial_spectral:
            self.spatial_spectral_branch = SpatialSpectralBranch(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_extra_bands=num_extra_bands,
                dropout=dropout,
                use_spectral_adapter=use_spectral_adapter,
            )
            self.alignment_head = TextPixelAlignmentHead(embed_dim=embed_dim)
        else:
            self.spatial_spectral_branch = None
            self.alignment_head = None

        if self.use_global_local:
            self.global_scene_encoder = GlobalSceneEncoder(
                embed_dim=embed_dim, grid_size=global_grid_size
            )
            self.local_tile_enhancer = LocalTileFeatureEnhancer(embed_dim=embed_dim)
            self.global_local_fusion = GlobalLocalContextFusion(
                embed_dim=embed_dim, num_heads=num_heads, dropout=dropout
            )
        else:
            self.global_scene_encoder = None
            self.local_tile_enhancer = None
            self.global_local_fusion = None

        if self.use_sensor_adaptation:
            self.sar_encoder = SAREncoder(out_dim=embed_dim, is_db=sar_is_db)
            self.sensor_alignment = CrossModalSensorAlignment(embed_dim=embed_dim, num_scales=4)
            self.sensor_fusion = TextConditionedSensorFusion(embed_dim=embed_dim)
        else:
            self.sar_encoder = None
            self.sensor_alignment = None
            self.sensor_fusion = None

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "TextGeoSeg":
        """Construct TextGeoSeg from a YAML/dict configuration."""
        mcfg = cfg.get("model", cfg)
        icfg = mcfg.get("image_encoder", {})
        tcfg = mcfg.get("text_encoder", {})
        fcfg = mcfg.get("fusion", {})
        dcfg = mcfg.get("decoder", {})
        scfg = mcfg.get("spatial_spectral", {})
        gcfg = mcfg.get("global_context", {})
        bcfg = mcfg.get("sensor_adaptation", {})
        embed_dim = int(icfg.get("out_dim", fcfg.get("embed_dim", 256)))
        return cls(
            backbone=icfg.get("backbone", "resnet34"),
            pretrained_image=bool(icfg.get("pretrained", False)),
            freeze_image_backbone=bool(icfg.get("freeze_backbone", False)),
            text_model_name=tcfg.get(
                "model_name", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            text_local_files_only=bool(tcfg.get("local_files_only", True)),
            freeze_text_encoder=bool(tcfg.get("freeze", True)),
            text_max_length=int(tcfg.get("max_length", 48)),
            embed_dim=embed_dim,
            fusion_strategy=fcfg.get("strategy", "hybrid"),
            num_heads=int(fcfg.get("num_heads", 8)),
            dropout=float(fcfg.get("dropout", 0.1)),
            num_classes=int(dcfg.get("num_classes", 1)),
            in_channels=int(icfg.get("in_channels", 3)),
            text_encoder_type=tcfg.get("encoder_type", "auto"),
            use_spatial_spectral=bool(scfg.get("enabled", False)),
            use_spectral_adapter=bool(scfg.get("use_spectral_adapter", True)),
            num_extra_bands=int(scfg.get("num_extra_bands", 3)),
            use_global_local=bool(gcfg.get("enabled", False)),
            global_grid_size=int(gcfg.get("grid_size", 8)),
            use_sensor_adaptation=bool(bcfg.get("enabled", False)),
            sar_is_db=bool(bcfg.get("sar_is_db", False)),
            use_boundary_head=bool(dcfg.get("use_boundary_head", False)),
            text_unfreeze_top_layers=int(tcfg.get("unfreeze_top_layers", 0)),
            text_use_mlp_proj=bool(tcfg.get("use_mlp_proj", False)),
        )

    def encode_text(
        self, queries: Sequence[str], device: torch.device
    ) -> TextFeatures:
        """Encode natural-language queries once (reusable across image tiles)."""
        return self.text_encoder.encode_queries(queries, device=device)

    def encode_global_context(
        self, global_images: torch.Tensor
    ) -> Optional[GlobalContextFeatures]:
        """Extract global scene context tokens from full-scene downsampled input."""
        if not self.use_global_local or self.global_scene_encoder is None:
            return None
        with torch.no_grad():
            g_feats = self.image_encoder(global_images)
        return self.global_scene_encoder(g_feats)

    def forward_with_text_features(
        self,
        images: Optional[torch.Tensor],
        text_feats: TextFeatures,
        return_attn: bool = False,
        rgb_01: Optional[torch.Tensor] = None,
        extra_bands: Optional[torch.Tensor] = None,
        band_mask: Optional[torch.Tensor] = None,
        global_ctx: Optional[GlobalContextFeatures] = None,
        tile_coords: Optional[torch.Tensor] = None,
        global_context_weight: float = 1.0,
        sar: Optional[torch.Tensor] = None,
        sar_band_mask: Optional[torch.Tensor] = None,
        has_optical: Optional[torch.Tensor] = None,
        has_sar: Optional[torch.Tensor] = None,
    ) -> TextGeoSegOutput:
        """Run visual/SAR encoding, optional spatial-spectral, global-local & sensor fusion, and decoding."""
        ref_tensor = images if images is not None else sar
        if ref_tensor is None:
            raise ValueError("Provide at least one input modality (`images` or `sar`).")
        target_size = (ref_tensor.shape[-2], ref_tensor.shape[-1])

        opt_feats = None
        opt_skips = None
        if images is not None and (has_optical is None or bool((has_optical > 0).any())):
            opt_feats, opt_skips = self.image_encoder.forward_with_highres(images)

        spatial_attn_map: Optional[torch.Tensor] = None
        if opt_feats is not None and self.use_spatial_spectral and self.spatial_spectral_branch is not None:
            opt_feats, spatial_attn_map = self.spatial_spectral_branch(
                opt_feats,
                text_feats,
                rgb_01=rgb_01,
                extra_bands=extra_bands,
                band_mask=band_mask,
            )

        opt_sensor_emb: Optional[torch.Tensor] = None
        sar_sensor_emb: Optional[torch.Tensor] = None
        modality_weights: Optional[tuple[torch.Tensor, torch.Tensor]] = None

        if self.use_sensor_adaptation and self.sar_encoder is not None and self.sensor_alignment is not None and self.sensor_fusion is not None:
            if opt_feats is not None:
                opt_feats, opt_sensor_emb = self.sensor_alignment.align_optical(opt_feats)
            sar_feats = None
            sar_skips = None
            if sar is not None and (has_sar is None or bool((has_sar > 0).any())):
                sar_feats, sar_skips = self.sar_encoder.forward_with_highres(
                    sar, sar_band_mask=sar_band_mask
                )
                sar_feats, sar_sensor_emb = self.sensor_alignment.align_sar(sar_feats)

            visual_feats, highres_skips, modality_weights = self.sensor_fusion(
                text_feats=text_feats,
                opt_feats=opt_feats,
                sar_feats=sar_feats,
                opt_skips=opt_skips,
                sar_skips=sar_skips,
                has_optical=has_optical,
                has_sar=has_sar,
            )
        else:
            if sar is not None and (has_sar is None or bool((has_sar > 0).any())) and opt_feats is None:
                raise RuntimeError(
                    "SAR-only inference requested on an optical-only model (sensor_adaptation is disabled)."
                )
            assert opt_feats is not None
            visual_feats, highres_skips = opt_feats, opt_skips

        if self.use_global_local and self.local_tile_enhancer is not None:
            visual_feats = self.local_tile_enhancer(visual_feats, tile_coords=tile_coords)
            if self.global_local_fusion is not None:
                if global_ctx is None and self.global_scene_encoder is not None:
                    global_ctx = self.global_scene_encoder(visual_feats)
                visual_feats = self.global_local_fusion(
                    visual_feats, global_ctx, context_weight=global_context_weight
                )

        fused_feats, attn_map = self.fusion(
            visual_feats, text_feats, return_attn=return_attn
        )
        decoded = self.decoder(
            fused_feats,
            text_feats,
            target_size=target_size,
            highres_skips=highres_skips,
        )
        logits = decoded["logits"]
        pixel_emb = decoded["pixel_embeddings"]
        edge_logits = decoded.get("edge_logits")
        sim_logits: Optional[torch.Tensor] = None
        if self.use_spatial_spectral and self.alignment_head is not None:
            pixel_emb, sim_logits = self.alignment_head(fused_feats[0], text_feats)

        probs = (
            torch.sigmoid(logits)
            if self.num_classes == 1
            else torch.softmax(logits, dim=1)
        )
        return TextGeoSegOutput(
            logits=logits,
            probs=probs,
            pixel_embeddings=pixel_emb,
            text_embedding=text_feats.sentence_embedding,
            attention_map=attn_map,
            spatial_attn_map=spatial_attn_map,
            sim_logits=sim_logits,
            opt_sensor_embedding=opt_sensor_emb,
            sar_sensor_embedding=sar_sensor_emb,
            modality_weights=modality_weights,
            edge_logits=edge_logits,
        )

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        queries: Optional[Sequence[str]] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        rgb_01: Optional[torch.Tensor] = None,
        extra_bands: Optional[torch.Tensor] = None,
        band_mask: Optional[torch.Tensor] = None,
        global_ctx: Optional[GlobalContextFeatures] = None,
        tile_coords: Optional[torch.Tensor] = None,
        global_context_weight: float = 1.0,
        sar: Optional[torch.Tensor] = None,
        sar_band_mask: Optional[torch.Tensor] = None,
        has_optical: Optional[torch.Tensor] = None,
        has_sar: Optional[torch.Tensor] = None,
    ) -> TextGeoSegOutput:
        """Run full text-guided segmentation across optical, multispectral, and/or SAR inputs."""
        ref_tensor = images if images is not None else sar
        if ref_tensor is None:
            raise ValueError("Provide at least one input modality (`images` or `sar`).")

        if queries is not None:
            text_feats = self.text_encoder.encode_queries(queries, device=ref_tensor.device)
        elif input_ids is not None and attention_mask is not None:
            text_feats = self.text_encoder(
                input_ids=input_ids, attention_mask=attention_mask
            )
        else:
            raise ValueError(
                "Provide either `queries` or both `input_ids` and `attention_mask`."
            )
        return self.forward_with_text_features(
            images,
            text_feats,
            return_attn=return_attn,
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
