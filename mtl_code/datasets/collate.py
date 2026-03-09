from __future__ import annotations
from typing import Any
import torch

def multitask_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    images = torch.stack([item["image"] for item in batch], dim=0)
    semseg_list = [item.get("semseg") for item in batch]
    depth_list = [item.get("depth") for item in batch]

    has_semseg_gt = torch.tensor(
        [bool(item.get("has_semseg_gt", s is not None)) for item, s in zip(batch, semseg_list)],
        dtype=torch.bool,
    )
    has_depth_gt = torch.tensor(
        [bool(item.get("has_depth_gt", d is not None)) for item, d in zip(batch, depth_list)],
        dtype=torch.bool,
    )

    out: dict[str, Any] = {
        "image": images,
        "id": [item.get("id") for item in batch],
        "dataset": [item.get("dataset") for item in batch],
        "has_semseg_gt": has_semseg_gt,
        "has_depth_gt": has_depth_gt,
    }

    if has_semseg_gt.any():
        ref_semseg = next(s for s in semseg_list if s is not None)
        semseg_filled = [s if s is not None else torch.full_like(ref_semseg, 255) for s in semseg_list]
        out["semseg"] = torch.stack(semseg_filled, dim=0)
    else:
        out["semseg"] = None

    if has_depth_gt.any():
        ref_depth = next(d for d in depth_list if d is not None)
        depth_filled = [d if d is not None else torch.zeros_like(ref_depth) for d in depth_list]
        out["depth"] = torch.stack(depth_filled, dim=0)
    else:
        out["depth"] = None

    return out