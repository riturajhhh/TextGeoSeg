"""Multi-scale spatial-spectral image encoder for satellite imagery."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models


def _make_norm(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ImageEncoder(nn.Module):
    """Pretrained multi-scale visual backbone with unified channel projections.

    Extracts 4 hierarchical feature maps at strides [4, 8, 16, 32] plus optional
    high-resolution detail skip maps at strides [1, 2] for sharp boundary delineation.
    """

    SUPPORTED_BACKBONES = ("resnet34", "resnet50", "convnext_tiny", "swin_t")

    def __init__(
        self,
        backbone: str = "resnet34",
        pretrained: bool = False,
        freeze_backbone: bool = False,
        out_dim: int = 256,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.out_dim = out_dim
        self.in_channels = in_channels

        self.backbone, stage_channels = self._build_backbone(
            self.backbone_name, pretrained=pretrained, in_channels=in_channels
        )
        self.stage_channels: Tuple[int, int, int, int] = stage_channels

        # 1x1 lateral projections unify feature dimensions across scales/backbones
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, out_dim, kernel_size=1, bias=False),
                    _make_norm(out_dim),
                    nn.SiLU(inplace=True),
                )
                for ch in stage_channels
            ]
        )

        # High-resolution detail skip branches (stride 1 and stride 2) for exact boundaries
        self.s1_dim = max(32, out_dim // 4)
        self.s2_dim = max(48, out_dim // 2)
        self.detail_s1 = nn.Sequential(
            nn.Conv2d(in_channels, self.s1_dim, kernel_size=3, padding=1, bias=False),
            _make_norm(self.s1_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.s1_dim, self.s1_dim, kernel_size=3, padding=1, bias=False),
            _make_norm(self.s1_dim),
            nn.SiLU(inplace=True),
        )
        if self.backbone_name in ("resnet34", "resnet50"):
            self.detail_s2 = nn.Sequential(
                nn.Conv2d(64, self.s2_dim, kernel_size=1, bias=False),
                _make_norm(self.s2_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.detail_s2 = nn.Sequential(
                nn.Conv2d(
                    in_channels, self.s2_dim, kernel_size=3, stride=2, padding=1, bias=False
                ),
                _make_norm(self.s2_dim),
                nn.SiLU(inplace=True),
            )

        if freeze_backbone:
            self.set_backbone_frozen(True)

    @staticmethod
    def _adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
        """Adapt a 3-channel input stem convolution for multispectral inputs."""
        if in_channels == conv.in_channels:
            return conv
        new_conv = nn.Conv2d(
            in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            bias=conv.bias is not None,
        )
        with torch.no_grad():
            mean_weight = conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
            if conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(conv.bias)
        return new_conv

    def _build_backbone(
        self, name: str, pretrained: bool, in_channels: int
    ) -> Tuple[nn.Module, Tuple[int, int, int, int]]:
        if name == "resnet34":
            weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet34(weights=weights)
            net.conv1 = self._adapt_first_conv(net.conv1, in_channels)
            del net.avgpool, net.fc
            return net, (64, 128, 256, 512)

        if name == "resnet50":
            weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
            net = tv_models.resnet50(weights=weights)
            net.conv1 = self._adapt_first_conv(net.conv1, in_channels)
            del net.avgpool, net.fc
            return net, (256, 512, 1024, 2048)

        if name == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = tv_models.convnext_tiny(weights=weights)
            net.features[0][0] = self._adapt_first_conv(net.features[0][0], in_channels)
            del net.avgpool, net.classifier
            return net, (96, 192, 384, 768)

        if name == "swin_t":
            weights = tv_models.Swin_T_Weights.DEFAULT if pretrained else None
            net = tv_models.swin_t(weights=weights)
            net.features[0][0] = self._adapt_first_conv(net.features[0][0], in_channels)
            del net.norm, net.permute, net.avgpool, net.flatten, net.head
            return net, (96, 192, 384, 768)

        raise ValueError(
            f"Unsupported backbone '{name}'. Choose from {self.SUPPORTED_BACKBONES}."
        )

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze pretrained backbone weights while keeping projections trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = not frozen

    def unfreeze_top_stages(self, include_layer2: bool = False) -> None:
        """Unfreeze high-level semantic stages (and optionally stride-8 layer2) for domain adaptation."""
        if self.backbone_name in ("resnet34", "resnet50"):
            layers = (
                (self.backbone.layer2, self.backbone.layer3, self.backbone.layer4)
                if include_layer2
                else (self.backbone.layer3, self.backbone.layer4)
            )
            for layer in layers:
                for param in layer.parameters():
                    param.requires_grad = True
        else:
            self.set_backbone_frozen(False)

    def _extract_raw_features(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        if self.backbone_name in ("resnet34", "resnet50"):
            s2_raw = self.backbone.relu(self.backbone.bn1(self.backbone.conv1(x)))
            stem = self.backbone.maxpool(s2_raw)
            c2 = self.backbone.layer1(stem)
            c3 = self.backbone.layer2(c2)
            c4 = self.backbone.layer3(c3)
            c5 = self.backbone.layer4(c4)
            return [c2, c3, c4, c5], s2_raw

        if self.backbone_name == "convnext_tiny":
            feats = self.backbone.features
            c2 = feats[1](feats[0](x))
            c3 = feats[3](feats[2](c2))
            c4 = feats[5](feats[4](c3))
            c5 = feats[7](feats[6](c4))
            return [c2, c3, c4, c5], None

        feats = self.backbone.features
        s2 = feats[1](feats[0](x))
        s3 = feats[3](feats[2](s2))
        s4 = feats[5](feats[4](s3))
        s5 = feats[7](feats[6](s4))
        return [t.permute(0, 3, 1, 2).contiguous() for t in (s2, s3, s4, s5)], None

    def forward_with_highres(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Return ([P2, P3, P4, P5], [S1, S2]) including stride-1 and stride-2 skips."""
        raw_feats, s2_raw = self._extract_raw_features(x)
        fpn_feats = [proj(feat) for proj, feat in zip(self.projections, raw_feats)]
        s1 = self.detail_s1(x)
        s2 = self.detail_s2(s2_raw) if s2_raw is not None else self.detail_s2(x)
        return fpn_feats, [s1, s2]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return multi-scale projected feature maps [P2, P3, P4, P5] at strides 4, 8, 16, 32."""
        raw_feats, _ = self._extract_raw_features(x)
        return [proj(feat) for proj, feat in zip(self.projections, raw_feats)]
