from __future__ import annotations
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from datasets.cityscape import CityscapesDataset
from datasets.collate import multitask_collate
from losses.depth_loss import compute_depth_loss
from losses.seg_loss import compute_seg_loss
from methods.base_method import BaseMethod
from methods import JTRMethod, SLMethod, SSLMethod
from models import MultiTaskResNet

@dataclass
class TrainConfig:
    method: str
    dataset: str
    data_root: str | None = None
    num_classes: int = 19
    backbone: str = "resnet34"
    pretrained: bool = True
    repr_dim: int = 128
    freeze_bn: bool = True
    batch_size: int = 2
    num_workers: int = 0
    pin_memory: bool = False
    epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    image_h: int | None = None
    image_w: int | None = None
    out_dir: str = "outputs"
    seed: int = 42
    log_interval: int = 20
    max_train_steps: int | None = None
    max_eval_batches: int | None = None
    partial_seg_only_ratio: float = 0.0

    # Common task weights
    seg_weight: float = 1.0
    depth_weight: float = 1.0

    # SSL
    lambda_u_seg: float = 1.0
    lambda_u_depth: float = 1.0
    seg_conf_threshold: float = 0.7
    depth_conf_threshold: float = 0.3
    depth_conf_alpha: float = 4.0
    ema_decay: float = 0.99

    # JTR
    lambda_jtr: float = 1.0
    seg_repr_key: str = "seg_repr"
    depth_repr_key: str = "depth_repr"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _image_size_from_cfg(cfg: TrainConfig) -> tuple[int, int] | None:
    if cfg.image_h is None or cfg.image_w is None:
        return None
    return (cfg.image_h, cfg.image_w)


def _resolve_data_root(dataset: str, data_root: str | None) -> str:
    if data_root:
        return data_root
    if dataset != "cityscapes":
        raise ValueError(f"Unsupported dataset: {dataset}")
    return "/home/wonseungwoo/dataset/cityscapes"


def build_dataset(cfg: TrainConfig, split: str):
    if cfg.dataset != "cityscapes":
        raise ValueError(f"Unsupported dataset: {cfg.dataset}")
    image_size = _image_size_from_cfg(cfg)
    kwargs = {}
    if image_size is not None:
        kwargs["image_size"] = image_size
    root = _resolve_data_root(cfg.dataset, cfg.data_root)
    return CityscapesDataset(root=root, split=split, **kwargs)

def build_dataloaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    ds_train = build_dataset(cfg, "train")
    ds_val = build_dataset(cfg, "val")
    ds_test = build_dataset(cfg, "test")
    eval_workers = (cfg.num_workers // 2) if cfg.num_workers > 0 else 0

    train_loader = DataLoader(
        ds_train,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(cfg.num_workers > 0),
        collate_fn=multitask_collate,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(eval_workers > 0),
        collate_fn=multitask_collate,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=(eval_workers > 0),
        collate_fn=multitask_collate,
    )
    return train_loader, val_loader, test_loader


def build_model(cfg: TrainConfig) -> MultiTaskResNet:
    return MultiTaskResNet(
        num_classes=cfg.num_classes,
        backbone=cfg.backbone,
        pretrained=cfg.pretrained,
        repr_dim=cfg.repr_dim,
        freeze_bn=cfg.freeze_bn,
    )


def build_method(cfg: TrainConfig):
    if cfg.method == "sl":
        return SLMethod(seg_weight=cfg.seg_weight, depth_weight=cfg.depth_weight)
    if cfg.method == "ssl":
        return SSLMethod(
            seg_weight=cfg.seg_weight,
            depth_weight=cfg.depth_weight,
            lambda_u_seg=cfg.lambda_u_seg,
            lambda_u_depth=cfg.lambda_u_depth,
            seg_conf_threshold=cfg.seg_conf_threshold,
            depth_conf_threshold=cfg.depth_conf_threshold,
            depth_conf_alpha=cfg.depth_conf_alpha,
            ema_decay=cfg.ema_decay,
        )
    if cfg.method == "jtr":
        return JTRMethod(
            seg_weight=cfg.seg_weight,
            depth_weight=cfg.depth_weight,
            lambda_jtr=cfg.lambda_jtr,
            seg_repr_key=cfg.seg_repr_key,
            depth_repr_key=cfg.depth_repr_key,
        )
    raise ValueError(f"Unsupported method: {cfg.method}")


def _to_device(x: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if x is None:
        return None
    return x.to(device, non_blocking=True)


def _apply_partial_label_simulation(batch: dict[str, Any], seg_only_ratio: float) -> None:
    if seg_only_ratio <= 0.0:
        return
    has_semseg_gt = batch.get("has_semseg_gt")
    has_depth_gt = batch.get("has_depth_gt")
    if has_semseg_gt is None or has_depth_gt is None:
        return

    has_semseg_gt = has_semseg_gt.bool()
    has_depth_gt = has_depth_gt.bool()
    eligible = has_semseg_gt & has_depth_gt
    if not eligible.any():
        return

    drop_mask = eligible & (torch.rand_like(eligible.float()) < seg_only_ratio)
    if not drop_mask.any():
        return

    new_has_depth = has_depth_gt.clone()
    new_has_depth[drop_mask] = False
    batch["has_depth_gt"] = new_has_depth

    if isinstance(batch.get("has_gt"), dict) and batch["has_gt"].get("depth") is not None:
        batch["has_gt"]["depth"] = new_has_depth

    depth = batch.get("depth")
    if depth is not None:
        depth = depth.clone()
        depth[drop_mask] = 0
        batch["depth"] = depth


def _get_has_gt(batch: dict[str, Any], task: str, device: torch.device) -> torch.Tensor | None:
    # Keep has_gt parsing consistent with methods.
    return BaseMethod.get_has_gt(batch, task, device)


def _fast_hist(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    valid = target != 255
    pred = pred[valid]
    target = target[valid]

    if target.numel() == 0:
        inter = torch.zeros(num_classes, dtype=torch.float64)
        union = torch.zeros(num_classes, dtype=torch.float64)
        return inter, union

    inter = torch.zeros(num_classes, dtype=torch.float64)
    union = torch.zeros(num_classes, dtype=torch.float64)
    for cls in range(num_classes):
        p = pred == cls
        t = target == cls
        inter[cls] = (p & t).sum().double()
        union[cls] = (p | t).sum().double()
    return inter, union


def evaluate_supervised(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()

    total_loss = 0.0
    total_seg_loss = 0.0
    total_depth_loss = 0.0
    steps = 0

    inter_sum = torch.zeros(num_classes, dtype=torch.float64)
    union_sum = torch.zeros(num_classes, dtype=torch.float64)
    depth_sq_sum = 0.0
    depth_abs_sum = 0.0
    depth_count = 0

    with torch.no_grad():
        for bidx, batch in enumerate(loader, start=1):
            images = _to_device(batch["image"], device)
            has_semseg_gt = _get_has_gt(batch, "semseg", device)
            has_depth_gt = _get_has_gt(batch, "depth", device)
            seg_target = _to_device(batch.get("semseg"), device)
            depth_target = _to_device(batch.get("depth"), device)

            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
                out = model(images)

                seg_loss = torch.zeros((), device=device)
                dep_loss = torch.zeros((), device=device)

                if out.get("semseg") is not None and seg_target is not None:
                    seg_loss = compute_seg_loss(out["semseg"], seg_target, has_semseg_gt=has_semseg_gt)

                if out.get("depth") is not None and depth_target is not None:
                    dep_loss = compute_depth_loss(out["depth"], depth_target, has_depth_gt=has_depth_gt)

                loss = seg_loss + dep_loss

            total_loss += float(loss.item())
            total_seg_loss += float(seg_loss.item())
            total_depth_loss += float(dep_loss.item())
            steps += 1

            if out.get("semseg") is not None and seg_target is not None and has_semseg_gt is not None and has_semseg_gt.any():
                valid = has_semseg_gt.bool()
                pred = torch.argmax(out["semseg"][valid], dim=1)
                tgt = seg_target[valid]
                if tgt.ndim == 4 and tgt.shape[1] == 1:
                    tgt = tgt.squeeze(1)
                i, u = _fast_hist(pred.cpu(), tgt.cpu(), num_classes)
                inter_sum += i
                union_sum += u

            if out.get("depth") is not None and depth_target is not None and has_depth_gt is not None and has_depth_gt.any():
                valid = has_depth_gt.bool()
                pred_d = out["depth"][valid]
                tgt_d = depth_target[valid]
                if tgt_d.ndim == 3:
                    tgt_d = tgt_d.unsqueeze(1)
                valid_px = torch.isfinite(tgt_d) & (tgt_d > 0)
                if valid_px.any():
                    diff = pred_d - tgt_d
                    depth_sq_sum += float(torch.sum((diff[valid_px]) ** 2).item())
                    depth_abs_sum += float(torch.sum(torch.abs(diff[valid_px])).item())
                    depth_count += int(valid_px.sum().item())

            if max_batches is not None and bidx >= max_batches:
                break

    iou = inter_sum / (union_sum + 1e-12)
    valid_iou = iou[union_sum > 0]
    miou = float(valid_iou.mean().item()) if valid_iou.numel() > 0 else 0.0

    rmse = (depth_sq_sum / max(depth_count, 1)) ** 0.5
    mae = depth_abs_sum / max(depth_count, 1)

    return {
        "loss": total_loss / max(steps, 1),
        "seg_loss": total_seg_loss / max(steps, 1),
        "depth_loss": total_depth_loss / max(steps, 1),
        "miou": miou,
        "depth_rmse": rmse,
        "depth_mae": mae,
        "depth_aerr": mae,
    }


def _color_map(num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    colors = np.zeros((max(num_classes, 256), 3), dtype=np.uint8)
    colors[:num_classes] = rng.integers(0, 255, size=(num_classes, 3), dtype=np.uint8)
    colors[255] = np.array([0, 0, 0], dtype=np.uint8)
    return colors


def _tensor_to_rgb_image(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().clamp(0.0, 1.0)
    x = (x * 255.0).byte().permute(1, 2, 0).numpy()
    return x


def _seg_to_rgb(mask: torch.Tensor, num_classes: int) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze(0)
    m = mask.detach().cpu().long().numpy()
    cmap = _color_map(num_classes)
    m = np.clip(m, 0, cmap.shape[0] - 1)
    return cmap[m]


def _depth_to_rgb(depth: torch.Tensor) -> np.ndarray:
    if depth.ndim == 3:
        depth = depth.squeeze(0)
    d = depth.detach().cpu().float().numpy()
    d = d - d.min()
    d = d / (d.max() + 1e-8)
    g = (d * 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def save_method_visual(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    num_classes: int,
    out_path: Path,
    seed: int,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    idx = rng.randint(0, len(dataset) - 1)
    sample = dataset[idx]

    image = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(image)

    pred_seg = torch.argmax(out["semseg"][0], dim=0)
    pred_depth = out["depth"][0]

    panels = []
    panels.append(_tensor_to_rgb_image(sample["image"]))
    panels.append(_seg_to_rgb(pred_seg, num_classes))
    panels.append(_depth_to_rgb(pred_depth))

    if sample.get("semseg") is not None:
        panels.append(_seg_to_rgb(sample["semseg"], num_classes))
    else:
        h, w = panels[0].shape[:2]
        panels.append(np.zeros((h, w, 3), dtype=np.uint8))

    if sample.get("depth") is not None:
        panels.append(_depth_to_rgb(sample["depth"]))
    else:
        h, w = panels[0].shape[:2]
        panels.append(np.zeros((h, w, 3), dtype=np.uint8))

    merged = np.concatenate(panels, axis=1)
    Image.fromarray(merged).save(out_path)

    return {"vis_index": idx, "vis_id": sample.get("id")}


def _jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, extra: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "extra": extra,
        },
        path,
    )


def update_comparison_summary(out_root: Path, run_record: dict[str, Any]) -> None:
    cmp_path = out_root / "comparison_summary.json"
    if cmp_path.exists():
        with cmp_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {"runs": []}

    payload["runs"].append(run_record)
    with cmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_experiment(cfg: TrainConfig) -> Path:
    set_seed(cfg.seed)
    cfg.data_root = _resolve_data_root(cfg.dataset, cfg.data_root)
    if cfg.num_classes != 19:
        raise ValueError(f"Cityscapes num_classes must be 19, got {cfg.num_classes}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Safer default for unstable systems (prevents aggressive kernel autotuning).
    torch.backends.cudnn.benchmark = False

    train_loader, val_loader, test_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    method = build_method(cfg)

    if isinstance(method, SSLMethod):
        method.attach_teacher_from_student(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.out_dir) / cfg.dataset / cfg.method / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    best_metric_key = "val_miou"
    best_mode = "max"
    best_score = float("-inf")
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        print(f"[Epoch {epoch:03d}/{cfg.epochs:03d}] start", flush=True)
        model.train()

        epoch_sums: dict[str, float] = {}
        steps = 0

        for step, batch in enumerate(train_loader, start=1):
            _apply_partial_label_simulation(batch, cfg.partial_seg_only_ratio)
            images = _to_device(batch["image"], device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(cfg.amp and device.type == "cuda")):
                model_output = model(images)
                losses = method.compute_losses(batch, model_output)
                total_loss = losses["total_loss"]

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if isinstance(method, SSLMethod):
                method.update_teacher_ema(model)

            for k, v in losses.items():
                epoch_sums[k] = epoch_sums.get(k, 0.0) + float(v.detach().item())
            steps += 1

            if cfg.log_interval > 0 and step % cfg.log_interval == 0:
                msg = f"[Epoch {epoch:03d} Step {step:04d}] loss={float(total_loss.detach().item()):.4f}"
                if device.type == "cuda":
                    mem_gb = torch.cuda.memory_allocated(device) / (1024**3)
                    msg += f" gpu_mem={mem_gb:.2f}GB"
                print(msg, flush=True)

            if cfg.max_train_steps is not None and step >= cfg.max_train_steps:
                break

        train_avg = {f"train_{k}": (v / max(steps, 1)) for k, v in epoch_sums.items()}
        val_metrics = evaluate_supervised(
            model,
            val_loader,
            device,
            cfg.num_classes,
            cfg.amp,
            max_batches=cfg.max_eval_batches,
        )
        val_metrics = {f"val_{k}": v for k, v in val_metrics.items()}

        row = {"epoch": epoch, **train_avg, **val_metrics}
        history.append(_jsonable(row))

        current_score = float(val_metrics[best_metric_key])
        is_better = (current_score > best_score) if best_mode == "max" else (current_score < best_score)
        if is_better:
            best_score = current_score
            best_epoch = epoch
            save_checkpoint(
                run_dir / "best.pt",
                model,
                optimizer,
                epoch,
                {
                    "best_epoch": best_epoch,
                    "best_metric_key": best_metric_key,
                    "best_mode": best_mode,
                    "best_score": best_score,
                    "config": asdict(cfg),
                },
            )

        save_checkpoint(
            run_dir / "last.pt",
            model,
            optimizer,
            epoch,
            {
                "best_epoch": best_epoch,
                "best_metric_key": best_metric_key,
                "best_mode": best_mode,
                "best_score": best_score,
                "config": asdict(cfg),
            },
        )

        print(
            f"[Epoch {epoch:03d}] train_total={train_avg.get('train_total_loss', 0.0):.4f} "
            f"val_loss={val_metrics['val_loss']:.4f} val_miou={val_metrics['val_miou']:.4f} "
            f"val_rmse={val_metrics['val_depth_rmse']:.4f} val_mae={val_metrics['val_depth_mae']:.4f} "
            f"best({best_metric_key})={best_score:.4f}"
        )
        print(f"[Epoch {epoch:03d}/{cfg.epochs:03d}] end", flush=True)

    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    final_metrics_raw = evaluate_supervised(
        model,
        val_loader,
        device,
        cfg.num_classes,
        cfg.amp,
        max_batches=cfg.max_eval_batches,
    )
    final_metrics = {f"final_{k}": v for k, v in final_metrics_raw.items()}

    vis_meta = save_method_visual(
        model=model,
        dataset=val_loader.dataset,
        device=device,
        num_classes=cfg.num_classes,
        out_path=run_dir / "vis.png",
        seed=cfg.seed,
    )

    metrics_payload = {
        "config": asdict(cfg),
        "best_epoch": best_epoch,
        "best_metric_key": best_metric_key,
        "best_mode": best_mode,
        "best_score": best_score,
        "history": history,
        "final_eval_split": "val",
        "final": _jsonable(final_metrics),
        "visualization": vis_meta,
    }
    save_json(run_dir / "metrics.json", metrics_payload)

    update_comparison_summary(
        Path(cfg.out_dir),
        {
            "dataset": cfg.dataset,
            "method": cfg.method,
            "run_dir": str(run_dir),
            "best_epoch": best_epoch,
            "best_metric_key": best_metric_key,
            "best_score": best_score,
            "final": _jsonable(final_metrics),
        },
    )

    print(f"Run finished: {run_dir}")
    print(f"Saved: best.pt, last.pt, metrics.json, vis.png")

    return run_dir
