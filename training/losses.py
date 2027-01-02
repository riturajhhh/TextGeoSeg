"""Loss functions for text-guided dense segmentation."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


from models.sensor_adaptation.modality_alignment import OpticalSARContrastiveLoss


class DiceLoss(nn.Module):
    """Soft binary Dice loss over samples containing foreground pixels."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        b = probs.shape[0]
        probs_f = probs.view(b, -1)
        targets_f = targets.view(b, -1)
        valid = targets_f.sum(dim=1) > 0.5
        if not valid.any():
            # All-negative batch: encourage low foreground probability cleanly
            return probs_f.mean() * 0.0
        probs_v = probs_f[valid]
        targets_v = targets_f[valid]
        intersection = (probs_v * targets_v).sum(dim=1)
        denom = probs_v.sum(dim=1) + targets_v.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Binary Focal Loss for handling extreme foreground-background imbalance."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - p_t).clamp(min=1e-6) ** self.gamma)
        return (focal_weight * bce).mean()


class BoundaryLoss(nn.Module):
    """Edge-aware loss combining spatial Sobel gradient matching and boundary-band BCE.

    Directly penalizes blurry or shifted object boundaries relative to the ground truth.
    """

    def __init__(self, band_width: int = 3) -> None:
        super().__init__()
        self.band_width = band_width
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _gradient_mag(self, x: torch.Tensor) -> torch.Tensor:
        sx = self.sobel_x.to(device=x.device, dtype=x.dtype)
        sy = self.sobel_y.to(device=x.device, dtype=x.dtype)
        gx = F.conv2d(x, sx, padding=1)
        gy = F.conv2d(x, sy, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        probs = torch.sigmoid(logits_f)
        # 1. Multi-scale spatial gradient magnitude matching (1x and 2x downsampled)
        grad_loss = F.l1_loss(self._gradient_mag(probs), self._gradient_mag(targets_f))
        if probs.shape[-2] >= 16 and probs.shape[-1] >= 16:
            probs_half = F.avg_pool2d(probs, kernel_size=2, stride=2)
            targets_half = F.avg_pool2d(targets_f, kernel_size=2, stride=2)
            grad_loss = 0.75 * grad_loss + 0.25 * F.l1_loss(
                self._gradient_mag(probs_half), self._gradient_mag(targets_half)
            )

        # 2. Boundary-band weighted BCE (3x3 morphological edge band around GT contours)
        pad = self.band_width // 2
        dilated = F.max_pool2d(targets_f, kernel_size=self.band_width, stride=1, padding=pad)
        eroded = 1.0 - F.max_pool2d(1.0 - targets_f, kernel_size=self.band_width, stride=1, padding=pad)
        edge_band = (dilated - eroded).clamp(0.0, 1.0)
        bce_map = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        band_denom = edge_band.sum().clamp(min=1.0)
        band_bce = (bce_map * edge_band).sum() / band_denom

        return grad_loss + 0.5 * band_bce


class EdgeContourLoss(nn.Module):
    """Direct full-resolution contour supervision for the auxiliary boundary head."""

    def __init__(self, band_width: int = 3) -> None:
        super().__init__()
        self.band_width = band_width
        self.dice = DiceLoss()

    def forward(self, edge_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        e_logits = edge_logits.float()
        targets_f = targets.float()
        pad = self.band_width // 2
        dilated = F.max_pool2d(targets_f, kernel_size=self.band_width, stride=1, padding=pad)
        eroded = 1.0 - F.max_pool2d(1.0 - targets_f, kernel_size=self.band_width, stride=1, padding=pad)
        edge_gt = (dilated - eroded).clamp(0.0, 1.0)

        # Class-balanced BCE so thin 1-3px edges receive strong positive gradient
        pos_count = edge_gt.sum().clamp(min=1.0)
        neg_count = (1.0 - edge_gt).sum().clamp(min=1.0)
        pos_weight = (neg_count / pos_count).clamp(min=1.0, max=15.0)
        bce = F.binary_cross_entropy_with_logits(e_logits, edge_gt, pos_weight=pos_weight)
        dice = self.dice(e_logits, edge_gt)
        return 0.5 * bce + 0.5 * dice


class ContrastiveAlignmentLoss(nn.Module):
    """Aligns foreground pixel embeddings with the corresponding text embedding."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        pixel_embeddings: torch.Tensor,
        text_embedding: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            pixel_embeddings = pixel_embeddings.float()
            text_embedding = text_embedding.float()
            targets = targets.float()
            h, w = pixel_embeddings.shape[-2:]
            mask_ds = F.interpolate(targets, size=(h, w), mode="nearest")

            fg_weights = mask_ds.squeeze(1)
            fg_sum = fg_weights.sum(dim=(-2, -1))
            valid = fg_sum > 0.5
            if not valid.any():
                return pixel_embeddings.sum() * 0.0

            vis_masked = pixel_embeddings[valid] * fg_weights[valid].unsqueeze(1)
            fg_proto = vis_masked.sum(dim=(-2, -1)) / fg_sum[valid].unsqueeze(-1)
            fg_proto = F.normalize(fg_proto, dim=-1)
            txt_valid = F.normalize(text_embedding[valid], dim=-1)

            if fg_proto.shape[0] >= 2:
                logits = (fg_proto @ txt_valid.T) / self.temperature
                labels = torch.arange(fg_proto.shape[0], device=logits.device)
                loss_v2t = F.cross_entropy(logits, labels)
                loss_t2v = F.cross_entropy(logits.T, labels)
                return 0.5 * (loss_v2t + loss_t2v)

            pos_sim = (fg_proto * txt_valid).sum(dim=-1)
            return (1.0 - pos_sim).mean()


class SpatialAttentionRegularizationLoss(nn.Module):
    """Supervises token-aware spatial attention maps against target foreground regions."""

    def forward(
        self, spatial_attn_map: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            spatial_attn_map = spatial_attn_map.float()
            targets = targets.float()
            h, w = spatial_attn_map.shape[-2:]
            target_ds = F.interpolate(targets, size=(h, w), mode="bilinear", align_corners=False)
            target_ds = (target_ds > 0.25).float()
            attn_clamped = spatial_attn_map.clamp(1e-5, 1.0 - 1e-5)
            bce = -(
                target_ds * torch.log(attn_clamped)
                + (1.0 - target_ds) * torch.log(1.0 - attn_clamped)
            ).mean()
            # Mild sparsity/sharpness entropy penalty so attention concentrates cleanly
            entropy = -(
                attn_clamped * torch.log(attn_clamped)
                + (1.0 - attn_clamped) * torch.log(1.0 - attn_clamped)
            ).mean()
            return bce + 0.1 * entropy


class SoftClDiceLoss(nn.Module):
    """Differentiable soft-clDice topology loss preserving thin road & river connectivity."""

    def __init__(self, iters: int = 3, smooth: float = 1.0) -> None:
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    @staticmethod
    def _soft_erode(x: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-x, kernel_size=(3, 1), stride=(1, 1), padding=(1, 0))
        p2 = -F.max_pool2d(-x, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1))
        return torch.min(p1, p2)

    @staticmethod
    def _soft_dilate(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)

    def _soft_skel(self, x: torch.Tensor) -> torch.Tensor:
        img = x
        skel = F.relu(img - self._soft_dilate(self._soft_erode(img)))
        for _ in range(self.iters):
            img = self._soft_erode(img)
            opened = self._soft_dilate(self._soft_erode(img))
            delta = F.relu(img - opened)
            skel = skel + F.relu(delta - skel * delta)
        return skel

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        valid = targets.view(targets.shape[0], -1).sum(dim=1) > 0.5
        if not valid.any():
            return probs.sum() * 0.0
        p = probs[valid]
        y = targets[valid]
        skel_p = self._soft_skel(p)
        skel_y = self._soft_skel(y)
        tprec = ((skel_p * y).sum(dim=(1, 2, 3)) + self.smooth) / (
            skel_p.sum(dim=(1, 2, 3)) + self.smooth
        )
        tsens = ((skel_y * p).sum(dim=(1, 2, 3)) + self.smooth) / (
            skel_y.sum(dim=(1, 2, 3)) + self.smooth
        )
        cl_dice = (2.0 * tprec * tsens) / (tprec + tsens).clamp(min=1e-6)
        return 1.0 - cl_dice.mean()


class TextGeoSegLoss(nn.Module):
    """Configurable weighted segmentation + boundary + clDice + cross-modal + spatial loss."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_weight: float = 0.0,
        boundary_weight: float = 0.5,
        contrastive_weight: float = 0.1,
        spatial_weight: float = 0.0,
        sensor_align_weight: float = 0.0,
        cldice_weight: float = 0.0,
        edge_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight
        self.contrastive_weight = contrastive_weight
        self.spatial_weight = spatial_weight
        self.sensor_align_weight = sensor_align_weight
        self.cldice_weight = cldice_weight
        self.edge_weight = edge_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss()
        self.boundary = BoundaryLoss()
        self.edge_contour = EdgeContourLoss()
        self.contrastive = ContrastiveAlignmentLoss()
        self.spatial_reg = SpatialAttentionRegularizationLoss()
        self.sensor_align = OpticalSARContrastiveLoss()
        self.cldice = SoftClDiceLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pixel_embeddings: torch.Tensor | None = None,
        text_embedding: torch.Tensor | None = None,
        spatial_attn_map: torch.Tensor | None = None,
        sim_logits: torch.Tensor | None = None,
        opt_sensor_embedding: torch.Tensor | None = None,
        sar_sensor_embedding: torch.Tensor | None = None,
        pair_valid_mask: torch.Tensor | None = None,
        edge_logits: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            logits = logits.float()
            targets = targets.float()
            if pixel_embeddings is not None:
                pixel_embeddings = pixel_embeddings.float()
            if text_embedding is not None:
                text_embedding = text_embedding.float()
            if spatial_attn_map is not None:
                spatial_attn_map = spatial_attn_map.float()
            if sim_logits is not None:
                sim_logits = sim_logits.float()
            if opt_sensor_embedding is not None:
                opt_sensor_embedding = opt_sensor_embedding.float()
            if sar_sensor_embedding is not None:
                sar_sensor_embedding = sar_sensor_embedding.float()
            if edge_logits is not None:
                edge_logits = edge_logits.float()

            total = logits.new_zeros(())
            components: Dict[str, torch.Tensor] = {}

            if self.bce_weight > 0:
                l_bce = self.bce(logits, targets)
                total = total + self.bce_weight * l_bce
                components["bce"] = l_bce.detach()

            if self.dice_weight > 0:
                l_dice = self.dice(logits, targets)
                total = total + self.dice_weight * l_dice
                components["dice"] = l_dice.detach()

            if self.focal_weight > 0:
                l_focal = self.focal(logits, targets)
                total = total + self.focal_weight * l_focal
                components["focal"] = l_focal.detach()

            if self.boundary_weight > 0:
                l_bnd = self.boundary(logits, targets)
                total = total + self.boundary_weight * l_bnd
                components["boundary"] = l_bnd.detach()

            if self.cldice_weight > 0:
                l_cld = self.cldice(logits, targets)
                total = total + self.cldice_weight * l_cld
                components["cldice"] = l_cld.detach()

            if self.edge_weight > 0 and edge_logits is not None:
                l_edge = self.edge_contour(edge_logits, targets)
                total = total + self.edge_weight * l_edge
                components["edge"] = l_edge.detach()

            if (
                self.contrastive_weight > 0
                and pixel_embeddings is not None
                and text_embedding is not None
            ):
                l_con = self.contrastive(pixel_embeddings, text_embedding, targets)
                if sim_logits is not None:
                    t_ds = F.interpolate(targets, size=sim_logits.shape[-2:], mode="nearest")
                    l_con = 0.5 * (l_con + F.binary_cross_entropy_with_logits(sim_logits, t_ds))
                total = total + self.contrastive_weight * l_con
                components["contrastive"] = l_con.detach()

            if self.spatial_weight > 0 and spatial_attn_map is not None:
                l_sp = self.spatial_reg(spatial_attn_map, targets)
                total = total + self.spatial_weight * l_sp
                components["spatial"] = l_sp.detach()

            if (
                self.sensor_align_weight > 0
                and opt_sensor_embedding is not None
                and sar_sensor_embedding is not None
            ):
                l_sar = self.sensor_align(
                    opt_sensor_embedding, sar_sensor_embedding, pair_valid_mask=pair_valid_mask
                )
                total = total + self.sensor_align_weight * l_sar
                components["sensor_align"] = l_sar.detach()

            components["loss"] = total
            return components
