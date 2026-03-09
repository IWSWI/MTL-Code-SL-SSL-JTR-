from __future__ import annotations

import copy
from contextlib import nullcontext
from typing import Any

import torch
import torch.nn.functional as F

from losses.depth_loss import compute_depth_loss
from losses.seg_loss import compute_seg_loss
from methods.base_method import BaseMethod

class SSLMethod(BaseMethod):
    """Semi-Supervised method with EMA teacher + pseudo labels.

    L_total = L_SL + lambda_u_seg * L_u_seg + lambda_u_depth * L_u_depth
    """

    def __init__(
        self,
        seg_weight: float = 1.0,
        depth_weight: float = 1.0,
        lambda_u_seg: float = 1.0,
        lambda_u_depth: float = 1.0,
        seg_conf_threshold: float = 0.7,
        depth_conf_threshold: float = 0.3,
        depth_conf_alpha: float = 4.0,
        ema_decay: float = 0.99,
        use_amp_teacher: bool = True,
        teacher_model: torch.nn.Module | None = None,
    ) -> None:
        self.seg_weight = seg_weight
        self.depth_weight = depth_weight
        self.lambda_u_seg = lambda_u_seg
        self.lambda_u_depth = lambda_u_depth
        self.seg_conf_threshold = seg_conf_threshold
        self.depth_conf_threshold = depth_conf_threshold
        self.depth_conf_alpha = depth_conf_alpha
        self.ema_decay = ema_decay
        self.use_amp_teacher = use_amp_teacher
        self.teacher_model = teacher_model

    def attach_teacher_from_student(self, student_model: torch.nn.Module) -> None:
        self.teacher_model = copy.deepcopy(student_model)
        self.teacher_model.eval()
        for p in self.teacher_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_teacher_ema(self, student_model: torch.nn.Module) -> None:
        if self.teacher_model is None:
            self.attach_teacher_from_student(student_model)
            return

        for t_p, s_p in zip(self.teacher_model.parameters(), student_model.parameters()):
            t_p.data.mul_(self.ema_decay).add_(s_p.data, alpha=1.0 - self.ema_decay)

    def _teacher_autocast(self, device: torch.device):
        enabled = self.use_amp_teacher and device.type == "cuda"
        if not enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)

    @torch.no_grad()
    def _teacher_forward(self, images: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor] | None:
        if self.teacher_model is None:
            return None

        self.teacher_model.eval()
        with self._teacher_autocast(device):
            out = self.teacher_model(images)
        return out

    def _pseudo_seg_loss(
        self,
        student_seg_logits: torch.Tensor,
        teacher_seg_logits: torch.Tensor,
        unlabeled_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_prob = torch.softmax(teacher_seg_logits.detach(), dim=1)
        conf, pseudo = torch.max(t_prob, dim=1)

        pixel_mask = (conf >= self.seg_conf_threshold) & unlabeled_mask[:, None, None]

        if not pixel_mask.any():
            zero = torch.zeros((), device=student_seg_logits.device)
            return zero, zero

        per_pixel = F.cross_entropy(student_seg_logits, pseudo, reduction="none")
        loss = (per_pixel * pixel_mask.float()).sum() / (pixel_mask.float().sum() + 1e-6)
        ratio = pixel_mask.float().mean()
        return loss, ratio

    def _depth_confidence_map(self, teacher_depth: torch.Tensor) -> torch.Tensor:
        dy = torch.abs(teacher_depth[:, :, 1:, :] - teacher_depth[:, :, :-1, :])
        dx = torch.abs(teacher_depth[:, :, :, 1:] - teacher_depth[:, :, :, :-1])

        grad = torch.zeros_like(teacher_depth)
        grad[:, :, 1:, :] += dy
        grad[:, :, :-1, :] += dy
        grad[:, :, :, 1:] += dx
        grad[:, :, :, :-1] += dx
        grad = grad / 2.0

        # Smooth regions are treated as more reliable pseudo labels.
        conf = torch.exp(-self.depth_conf_alpha * grad)
        return conf

    def _pseudo_depth_loss(
        self,
        student_depth: torch.Tensor,
        teacher_depth: torch.Tensor,
        unlabeled_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conf = self._depth_confidence_map(teacher_depth.detach())
        pixel_mask = (conf >= self.depth_conf_threshold) & unlabeled_mask[:, None, None, None]

        if not pixel_mask.any():
            zero = torch.zeros((), device=student_depth.device)
            return zero, zero

        per_pixel = torch.abs(student_depth - teacher_depth.detach())
        loss = (per_pixel * pixel_mask.float()).sum() / (pixel_mask.float().sum() + 1e-6)
        ratio = pixel_mask.float().mean()
        return loss, ratio

    def compute_losses(
        self,
        batch: dict[str, Any],
        model_output: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        device = model_output[next(iter(model_output))].device
        zero = torch.tensor(0.0, device=device)

        has_semseg_gt = self.get_has_gt(batch, "semseg", device)
        has_depth_gt = self.get_has_gt(batch, "depth", device)

        seg_logits = model_output.get("semseg")
        seg_target = batch.get("semseg")
        if seg_logits is not None and seg_target is not None:
            seg_target = seg_target.to(device)
            l_seg = compute_seg_loss(seg_logits, seg_target, has_semseg_gt=has_semseg_gt)
        else:
            l_seg = zero

        depth_pred = model_output.get("depth")
        depth_target = batch.get("depth")
        if depth_pred is not None and depth_target is not None:
            depth_target = depth_target.to(device)
            l_depth = compute_depth_loss(depth_pred, depth_target, has_depth_gt=has_depth_gt)
        else:
            l_depth = zero

        l_sl = self.seg_weight * l_seg + self.depth_weight * l_depth

        images = batch.get("image")
        if images is not None:
            images = images.to(device, non_blocking=True)

        teacher_output = self._teacher_forward(images, device) if images is not None else None

        l_u_seg = zero
        l_u_depth = zero
        seg_conf_ratio = torch.tensor(0.0, device=device)
        depth_conf_ratio = torch.tensor(0.0, device=device)

        if teacher_output is not None:
            if seg_logits is not None and teacher_output.get("semseg") is not None and has_semseg_gt is not None:
                unlabeled_seg = ~has_semseg_gt
                if unlabeled_seg.any():
                    l_u_seg, seg_conf_ratio = self._pseudo_seg_loss(
                        student_seg_logits=seg_logits,
                        teacher_seg_logits=teacher_output["semseg"],
                        unlabeled_mask=unlabeled_seg,
                    )

            if depth_pred is not None and teacher_output.get("depth") is not None and has_depth_gt is not None:
                unlabeled_depth = ~has_depth_gt
                if unlabeled_depth.any():
                    l_u_depth, depth_conf_ratio = self._pseudo_depth_loss(
                        student_depth=depth_pred,
                        teacher_depth=teacher_output["depth"],
                        unlabeled_mask=unlabeled_depth,
                    )

        l_ssl = self.lambda_u_seg * l_u_seg + self.lambda_u_depth * l_u_depth
        total = l_sl + l_ssl

        return {
            "total_loss": total,
            "sl_loss": l_sl,
            "ssl_loss": l_ssl,
            "seg_loss": l_seg,
            "depth_loss": l_depth,
            "pseudo_seg_loss": l_u_seg,
            "pseudo_depth_loss": l_u_depth,
            "seg_conf_ratio": seg_conf_ratio,
            "depth_conf_ratio": depth_conf_ratio,
        }
