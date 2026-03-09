from __future__ import annotations
from typing import Any
import torch
from losses.jtr_loss import JTRLoss
from methods.base_method import BaseMethod

class JTRMethod(BaseMethod):
    def __init__(
        self,
        seg_weight: float = 1.0,
        depth_weight: float = 1.0,
        lambda_jtr: float = 1.0,
        seg_repr_key: str = "seg_repr",
        depth_repr_key: str = "depth_repr",
    ) -> None:
        self.jtr_loss_fn = JTRLoss(
            seg_weight=seg_weight,
            depth_weight=depth_weight,
            lambda_jtr=lambda_jtr,
        )
        self.seg_repr_key = seg_repr_key
        self.depth_repr_key = depth_repr_key

    def compute_losses(
        self,
        batch: dict[str, Any],
        model_output: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = model_output[next(iter(model_output))].device

        seg_logits = model_output.get("semseg")
        depth_pred = model_output.get("depth")
        seg_repr = model_output.get(self.seg_repr_key)
        depth_repr = model_output.get(self.depth_repr_key)

        gt_dict = batch.get("gt")
        seg_target = batch.get("semseg")
        depth_target = batch.get("depth")
        if seg_target is None and isinstance(gt_dict, dict):
            seg_target = gt_dict.get("semseg")
        if depth_target is None and isinstance(gt_dict, dict):
            depth_target = gt_dict.get("depth")
        has_semseg_gt = self.get_has_gt(batch, "semseg", device)
        has_depth_gt = self.get_has_gt(batch, "depth", device)

        missing = []
        if seg_logits is None:
            missing.append("model_output['semseg']")
        if depth_pred is None:
            missing.append("model_output['depth']")
        if seg_repr is None:
            missing.append(f"model_output['{self.seg_repr_key}']")
        if depth_repr is None:
            missing.append(f"model_output['{self.depth_repr_key}']")
        if seg_target is None:
            missing.append("batch['semseg'] or batch['gt']['semseg']")
        if depth_target is None:
            missing.append("batch['depth'] or batch['gt']['depth']")

        if missing:
            raise ValueError("JTRMethod missing required tensors: " + ", ".join(missing))

        seg_target = seg_target.to(device)
        depth_target = depth_target.to(device)

        total, logs = self.jtr_loss_fn(
            seg_logits=seg_logits,
            seg_target=seg_target,
            depth_pred=depth_pred,
            depth_target=depth_target,
            seg_repr=seg_repr,
            depth_repr=depth_repr,
            has_semseg_gt=has_semseg_gt,
            has_depth_gt=has_depth_gt,
        )

        return {
            "total_loss": total,
            "sl_loss": logs["sl_loss"],
            "seg_loss": logs["seg_loss"],
            "depth_loss": logs["depth_loss"],
            "jtr_loss": logs["jtr_loss"],
            "weighted_jtr_loss": logs["weighted_jtr_loss"],
        }
