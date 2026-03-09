import torch
import torch.nn as nn

# Cross-entropy for semantic segmentation.
seg_loss = nn.CrossEntropyLoss(ignore_index=255)

def compute_seg_loss(
    seg_logits: torch.Tensor,
    seg_target: torch.Tensor,
    has_semseg_gt: torch.Tensor | None = None,
) -> torch.Tensor:
    if seg_target.ndim == 4 and seg_target.size(1) == 1:
        seg_target = seg_target.squeeze(1)

    if has_semseg_gt is not None:
        valid = has_semseg_gt.bool().to(seg_logits.device)
        if valid.ndim != 1:
            valid = valid.view(-1)
        if not valid.any():
            return seg_logits.sum() * 0.0
        seg_logits = seg_logits[valid]
        seg_target = seg_target[valid]

    return seg_loss(seg_logits, seg_target.long())