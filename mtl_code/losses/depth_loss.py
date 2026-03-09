import torch
import torch.nn as nn

# L1 loss for depth regression.
depth_loss = nn.L1Loss()

def compute_depth_loss(
    depth_pred: torch.Tensor,
    depth_target: torch.Tensor,
    has_depth_gt: torch.Tensor | None = None,
) -> torch.Tensor:
    if depth_target.ndim == 3:
        depth_target = depth_target.unsqueeze(1)

    if has_depth_gt is not None:
        valid = has_depth_gt.bool().to(depth_pred.device)
        if valid.ndim != 1:
            valid = valid.view(-1)
        if not valid.any():
            return depth_pred.sum() * 0.0
        depth_pred = depth_pred[valid]
        depth_target = depth_target[valid]

    depth_target = depth_target.float()

    # Ignore invalid disparity/depth pixels (0 is invalid in Cityscapes disparity).
    valid_px = torch.isfinite(depth_target) & (depth_target > 0)
    if not valid_px.any():
        return depth_pred.sum() * 0.0

    pred_v = depth_pred[valid_px]
    tgt_v = depth_target[valid_px]
    return depth_loss(pred_v, tgt_v)
