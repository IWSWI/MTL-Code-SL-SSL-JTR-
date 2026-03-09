from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch

class BaseMethod(ABC):
    @abstractmethod
    def compute_losses(
        self,
        batch: dict[str, Any],
        model_output: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @staticmethod
    def get_has_gt(batch: dict[str, Any], task: str, device: torch.device) -> torch.Tensor | None:
        has_gt = batch.get("has_gt")
        if isinstance(has_gt, dict) and task in has_gt:
            return has_gt[task].to(device, non_blocking=True).bool()

        key = f"has_{task}_gt"
        if key in batch and batch[key] is not None:
            return batch[key].to(device, non_blocking=True).bool()

        return None
