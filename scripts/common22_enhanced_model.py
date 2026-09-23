#!/usr/bin/env python3
"""Enhanced common22 SwinUNETR with hierarchical and tri-planar refinement."""

from __future__ import annotations

import torch
from monai.networks.nets import SwinUNETR
from torch import nn

from common22_common import NUM_CLASSES_COMMON22, NUM_CLASSES_TOTAL11


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ChannelSpatialAttention3D(nn.Module):
    """Compact CBAM-style attention for 3D decoder refinement features."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.channel_mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial_gate = nn.Conv3d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(features, dim=(2, 3, 4), keepdim=True)
        max_pool = torch.amax(features, dim=(2, 3, 4), keepdim=True)
        channel_weight = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool))
        attended = features * channel_weight
        spatial_summary = torch.cat(
            [torch.mean(attended, dim=1, keepdim=True), torch.amax(attended, dim=1, keepdim=True)],
            dim=1,
        )
        spatial_weight = torch.sigmoid(self.spatial_gate(spatial_summary))
        return attended * spatial_weight


class PlaneBranch(nn.Module):
    def __init__(self, channels: int, kernel_size: tuple[int, int, int]) -> None:
        super().__init__()
        padding = tuple(size // 2 for size in kernel_size)
        self.block = nn.Sequential(
            nn.Conv3d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=channels,
                bias=False,
            ),
            nn.Conv3d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(features)


class TriPlanarAttentionRefiner(nn.Module):
    """
    Learn a softmax-weighted fusion of axial, coronal, and sagittal 2D context.

    The branches are anisotropic convolutions applied to a 3D feature map. This
    retains a single end-to-end model while borrowing CerebNet's multi-view
    motivation without requiring three separately trained 2D networks.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_channels: int = 48,
        dropout: float = 0.1,
        use_attention: bool = True,
        use_triplanar: bool = True,
    ) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.use_triplanar = use_triplanar
        self.project = nn.Sequential(
            nn.Conv3d(num_classes, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
        )
        self.axial = PlaneBranch(hidden_channels, (1, 3, 3))
        self.coronal = PlaneBranch(hidden_channels, (3, 1, 3))
        self.sagittal = PlaneBranch(hidden_channels, (3, 3, 1))
        self.fusion_logits = nn.Parameter(torch.zeros(3))
        self.attention = ChannelSpatialAttention3D(hidden_channels)
        self.dropout = nn.Dropout3d(dropout)
        self.common22_head = nn.Conv3d(hidden_channels, num_classes, kernel_size=1)
        self.total11_head = nn.Conv3d(hidden_channels, NUM_CLASSES_TOTAL11, kernel_size=1)

    def fusion_weights(self) -> torch.Tensor:
        return torch.softmax(self.fusion_logits, dim=0)

    def forward(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.project(logits)
        if self.use_triplanar:
            branches = torch.stack(
                [self.axial(features), self.coronal(features), self.sagittal(features)],
                dim=0,
            )
            weights = self.fusion_weights().view(3, 1, 1, 1, 1, 1)
            fused = torch.sum(branches * weights, dim=0)
        else:
            fused = features
        if self.use_attention:
            fused = fused + self.attention(fused)
        fused = self.dropout(fused)
        refined_common22 = logits + self.common22_head(fused)
        total11_logits = self.total11_head(fused)
        return refined_common22, total11_logits


class HierarchicalTriPlanarSwinUNETR(nn.Module):
    """SwinUNETR-V2 backbone plus tri-planar attention and total11 supervision."""

    def __init__(
        self,
        *,
        feature_size: int = 24,
        use_checkpoint: bool = False,
        use_swin_v2: bool = True,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.0,
        dropout_path_rate: float = 0.1,
        refiner_channels: int = 48,
        refiner_dropout: float = 0.1,
        use_attention: bool = True,
        use_triplanar: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = SwinUNETR(
            in_channels=1,
            out_channels=NUM_CLASSES_COMMON22,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
            spatial_dims=3,
            use_v2=use_swin_v2,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            dropout_path_rate=dropout_path_rate,
        )
        self.refiner = TriPlanarAttentionRefiner(
            num_classes=NUM_CLASSES_COMMON22,
            hidden_channels=refiner_channels,
            dropout=refiner_dropout,
            use_attention=use_attention,
            use_triplanar=use_triplanar,
        )

    def forward_with_aux(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.refiner(self.backbone(image))

    def forward(
        self,
        image: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        common22_logits, total11_logits = self.forward_with_aux(image)
        if return_aux:
            return common22_logits, total11_logits
        return common22_logits

    def tri_planar_weights(self) -> dict[str, float]:
        weights = self.refiner.fusion_weights().detach().cpu().tolist()
        return {
            "axial": float(weights[0]),
            "coronal": float(weights[1]),
            "sagittal": float(weights[2]),
        }
