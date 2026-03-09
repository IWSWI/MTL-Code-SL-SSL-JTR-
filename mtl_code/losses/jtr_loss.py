import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.depth_loss import compute_depth_loss
from losses.seg_loss import compute_seg_loss


class JTRLoss(nn.Module):
    """JTR objective used in the paper:
        min_{phi, psi, theta1, theta2} (L_SL + L_JTR)

    L_SL  = supervised multitask loss (segmentation + depth)
    L_JTR = representation alignment regularization between tasks
    """

    def __init__(
        self,
        seg_weight: float = 1.0,
        depth_weight: float = 1.0,
        lambda_jtr: float = 1.0,
    ) -> None:
        super().__init__()
        self.seg_weight = seg_weight
        self.depth_weight = depth_weight
        self.lambda_jtr = lambda_jtr

    def _flatten_representation(self, x: torch.Tensor) -> torch.Tensor:
        # Convert [B, C, H, W] or [B, D] into [B, D] for alignment.
        if x.ndim > 2:
            x = F.adaptive_avg_pool2d(x, output_size=1).flatten(1)
        else:
            x = x.flatten(1)
        return x

    def _jtr_regularization(self, seg_repr: torch.Tensor, depth_repr: torch.Tensor) -> torch.Tensor:
        seg_r = self._flatten_representation(seg_repr)
        dep_r = self._flatten_representation(depth_repr)

        # Align task representations: 1 - cosine similarity.
        cos_sim = F.cosine_similarity(seg_r, dep_r, dim=1)
        return (1.0 - cos_sim).mean()

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_target: torch.Tensor,
        depth_pred: torch.Tensor,
        depth_target: torch.Tensor,
        seg_repr: torch.Tensor,
        depth_repr: torch.Tensor,
        has_semseg_gt: torch.Tensor | None = None,
        has_depth_gt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_seg = compute_seg_loss(seg_logits, seg_target, has_semseg_gt=has_semseg_gt)
        l_depth = compute_depth_loss(depth_pred, depth_target, has_depth_gt=has_depth_gt)
        l_sl = self.seg_weight * l_seg + self.depth_weight * l_depth

        if has_semseg_gt is not None and has_depth_gt is not None:
            valid = has_semseg_gt.bool().to(seg_repr.device) & has_depth_gt.bool().to(seg_repr.device)
            if valid.ndim != 1:
                valid = valid.view(-1)
            if valid.any():
                l_jtr = self._jtr_regularization(seg_repr[valid], depth_repr[valid])
            else:
                l_jtr = seg_repr.sum() * 0.0
        else:
            l_jtr = self._jtr_regularization(seg_repr, depth_repr)

        total = l_sl + self.lambda_jtr * l_jtr

        logs = {
            "total_loss": total,
            "sl_loss": l_sl,
            "seg_loss": l_seg,
            "depth_loss": l_depth,
            "jtr_loss": l_jtr,
            "weighted_jtr_loss": self.lambda_jtr * l_jtr,
        }
        return total, logs
