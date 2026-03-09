from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34

class MultiTaskResNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet34",
        pretrained: bool = True,
        repr_dim: int = 128,
        freeze_bn: bool = True,
    ) -> None:
        super().__init__()
        self.freeze_bn = freeze_bn

        if backbone == "resnet18":
            net = resnet18(weights="DEFAULT" if pretrained else None)
            feat_ch = 512
        elif backbone == "resnet34":
            net = resnet34(weights="DEFAULT" if pretrained else None)
            feat_ch = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}. Use 'resnet18' or 'resnet34'.")

        self.stem = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
        )
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4

        # Lightweight segmentation fusion: use layer3(1/16) + layer4(1/32)
        # to recover details while keeping memory modest.
        seg_ch = 128
        depth_ch = 256
        self.seg_l3_proj = nn.Conv2d(256, seg_ch, kernel_size=1, bias=False)
        self.seg_l4_proj = nn.Conv2d(feat_ch, seg_ch, kernel_size=1, bias=False)
        self.seg_fuse = nn.Sequential(
            nn.Conv2d(seg_ch * 2, seg_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(seg_ch),
            nn.ReLU(inplace=True),
        )
        self.seg_classifier = nn.Conv2d(seg_ch, num_classes, kernel_size=1)

        self.depth_feat = nn.Sequential(
            nn.Conv2d(feat_ch, depth_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(depth_ch),
            nn.ReLU(inplace=True),
        )
        self.depth_predictor = nn.Conv2d(depth_ch, 1, kernel_size=1)

        # Task-specific repr: project features right before each task predictor.
        self.seg_repr_proj = nn.Conv2d(seg_ch, repr_dim, kernel_size=1)
        self.depth_repr_proj = nn.Conv2d(depth_ch, repr_dim, kernel_size=1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        if self.freeze_bn:
            self._freeze_batch_norm()

    def _freeze_batch_norm(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for p in module.parameters():
                    p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_bn:
            # Keep BN layers in eval mode even during training.
            self._freeze_batch_norm()
        return self

    def _extract_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        feat_l3 = self.layer3(x)
        feat_l4 = self.layer4(feat_l3)
        return feat_l3, feat_l4

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        in_hw = x.shape[-2:]
        feat_l3, feat_l4 = self._extract_features(x)

        seg_l3 = self.seg_l3_proj(feat_l3)
        seg_l4 = self.seg_l4_proj(feat_l4)
        seg_l4 = F.interpolate(seg_l4, size=seg_l3.shape[-2:], mode="bilinear", align_corners=False)
        seg_feat = self.seg_fuse(torch.cat([seg_l3, seg_l4], dim=1))
        seg_logits = self.seg_classifier(seg_feat)

        depth_feat = self.depth_feat(feat_l4)
        depth_pred = self.depth_predictor(depth_feat)

        seg_logits = F.interpolate(seg_logits, size=in_hw, mode="bilinear", align_corners=False)
        depth_pred = F.interpolate(depth_pred, size=in_hw, mode="bilinear", align_corners=False)

        seg_repr = self.seg_repr_proj(seg_feat)
        depth_repr = self.depth_repr_proj(depth_feat)

        # GAP to representation vectors [B, D] for memory-efficient JTR alignment.
        seg_repr = self.gap(seg_repr).flatten(1)
        depth_repr = self.gap(depth_repr).flatten(1)

        return {
            "semseg": seg_logits,
            "depth": depth_pred,
            "seg_repr": seg_repr,
            "depth_repr": depth_repr,
        }
