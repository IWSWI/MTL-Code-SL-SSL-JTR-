from __future__ import annotations
from typing import Any
import torch
from losses.depth_loss import compute_depth_loss
from losses.seg_loss import compute_seg_loss
from methods.base_method import BaseMethod

class SLMethod(BaseMethod):
    def __init__(self, seg_weight: float = 1.0, depth_weight: float = 1.0) -> None:
        self.seg_weight = seg_weight
        self.depth_weight = depth_weight

    def compute_losses(
        self,
        batch: dict[str, Any],
        model_output: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = model_output[next(iter(model_output))].device

        zero = torch.zeros((), device=device)

        seg_logits = model_output.get("semseg")
        seg_target = batch.get("semseg")
        has_semseg_gt = self.get_has_gt(batch, "semseg", device)
        has_any_seg_gt = False
        if has_semseg_gt is not None:
            has_any_seg_gt = bool(has_semseg_gt.any().item())
        elif seg_target is not None:
            has_any_seg_gt = True

        if seg_target is None and has_any_seg_gt:
            raise ValueError("Inconsistent batch: segmentation GT mask indicates labels, but batch['semseg'] is None.")

        if seg_logits is None and has_any_seg_gt:
            raise ValueError("Model output missing 'semseg' while segmentation GT exists in batch.")

        if seg_logits is not None and seg_target is not None:
            seg_target = seg_target.to(device)
            seg = compute_seg_loss(seg_logits, seg_target, has_semseg_gt=has_semseg_gt)
        else:
            seg = zero

        depth_pred = model_output.get("depth")
        depth_target = batch.get("depth")
        has_depth_gt = self.get_has_gt(batch, "depth", device)
        has_any_depth_gt = False
        if has_depth_gt is not None:
            has_any_depth_gt = bool(has_depth_gt.any().item())
        elif depth_target is not None:
            has_any_depth_gt = True

        if depth_target is None and has_any_depth_gt:
            raise ValueError("Inconsistent batch: depth GT mask indicates labels, but batch['depth'] is None.")

        if depth_pred is None and has_any_depth_gt:
            raise ValueError("Model output missing 'depth' while depth GT exists in batch.")

        if depth_pred is not None and depth_target is not None:
            depth_target = depth_target.to(device)
            dep = compute_depth_loss(depth_pred, depth_target, has_depth_gt=has_depth_gt)
        else:
            dep = zero

        l_sl = self.seg_weight * seg + self.depth_weight * dep

        return {
            "total_loss": l_sl,
            "sl_loss": l_sl,
            "seg_loss": seg,
            "depth_loss": dep,
        }
