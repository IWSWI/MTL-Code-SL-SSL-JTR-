from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import TrainConfig, build_dataset, build_model


def _latest_run(base: Path, dataset: str, method: str) -> Path:
    root = base / dataset / method
    if not root.exists():
        raise FileNotFoundError(f"Run root does not exist: {root}")
    runs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No runs found in: {root}")
    return runs[-1]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _tensor_to_rgb_image(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().clamp(0.0, 1.0)
    return (x * 255.0).byte().permute(1, 2, 0).numpy()


def _color_map(num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    colors = np.zeros((max(num_classes, 256), 3), dtype=np.uint8)
    colors[:num_classes] = rng.integers(0, 255, size=(num_classes, 3), dtype=np.uint8)
    colors[255] = np.array([0, 0, 0], dtype=np.uint8)
    return colors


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


def _load_model_from_run(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    metrics = _read_json(run_dir / "metrics.json")
    cfg = metrics["config"]

    model = build_model(
        TrainConfig(
            method=cfg["method"],
            dataset=cfg["dataset"],
            data_root=cfg["data_root"],
            num_classes=cfg["num_classes"],
            backbone=cfg["backbone"],
            pretrained=False,
            repr_dim=cfg.get("repr_dim", 128),
            freeze_bn=cfg.get("freeze_bn", True),
        )
    ).to(device)

    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, metrics


def _read_final_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    # New schema uses "final"; keep fallback for older runs that used "test".
    final = metrics.get("final")
    if isinstance(final, dict):
        return final
    legacy = metrics.get("test")
    if isinstance(legacy, dict):
        return legacy
    return {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare SL/SSL/JTR runs")
    p.add_argument("--dataset", choices=["cityscapes"], default="cityscapes")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--sl-run", default=None)
    p.add_argument("--ssl-run", default=None)
    p.add_argument("--jtr-run", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include-depth-row", action=argparse.BooleanOptionalAction, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)

    sl_run = Path(args.sl_run) if args.sl_run else _latest_run(out_root, args.dataset, "sl")
    ssl_run = Path(args.ssl_run) if args.ssl_run else _latest_run(out_root, args.dataset, "ssl")
    jtr_run = Path(args.jtr_run) if args.jtr_run else _latest_run(out_root, args.dataset, "jtr")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sl_model, sl_metrics = _load_model_from_run(sl_run, device)
    ssl_model, ssl_metrics = _load_model_from_run(ssl_run, device)
    jtr_model, jtr_metrics = _load_model_from_run(jtr_run, device)

    base_cfg = sl_metrics["config"]
    dataset_cfg = TrainConfig(
        method="sl",
        dataset=base_cfg["dataset"],
        data_root=base_cfg["data_root"],
        num_classes=base_cfg["num_classes"],
        image_h=base_cfg.get("image_h"),
        image_w=base_cfg.get("image_w"),
    )
    ds_test = build_dataset(dataset_cfg, "val")

    vis_indices = {
        "sl": sl_metrics.get("visualization", {}).get("vis_index"),
        "ssl": ssl_metrics.get("visualization", {}).get("vis_index"),
        "jtr": jtr_metrics.get("visualization", {}).get("vis_index"),
    }
    available = [v for v in vis_indices.values() if v is not None]
    if vis_indices["sl"] is not None:
        idx = int(vis_indices["sl"])
        index_source = "sl_metrics.visualization.vis_index"
    elif available:
        idx = int(available[0])
        index_source = "first_available_run_visualization.vis_index"
    else:
        rng = random.Random(args.seed)
        idx = rng.randint(0, len(ds_test) - 1)
        index_source = "random_fallback"

    idx = max(0, min(idx, len(ds_test) - 1))
    sample = ds_test[idx]

    image = sample["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        sl_out = sl_model(image)
        ssl_out = ssl_model(image)
        jtr_out = jtr_model(image)

    original = _tensor_to_rgb_image(sample["image"])
    sl_pred = _seg_to_rgb(torch.argmax(sl_out["semseg"][0], dim=0), dataset_cfg.num_classes)
    ssl_pred = _seg_to_rgb(torch.argmax(ssl_out["semseg"][0], dim=0), dataset_cfg.num_classes)
    jtr_pred = _seg_to_rgb(torch.argmax(jtr_out["semseg"][0], dim=0), dataset_cfg.num_classes)

    if sample.get("semseg") is not None:
        label = _seg_to_rgb(sample["semseg"], dataset_cfg.num_classes)
    else:
        h, w = original.shape[:2]
        label = np.zeros((h, w, 3), dtype=np.uint8)

    seg_row = np.concatenate([original, sl_pred, ssl_pred, jtr_pred, label], axis=1)

    include_depth_row = args.include_depth_row
    if include_depth_row is None:
        include_depth_row = False

    panel = seg_row
    if include_depth_row:
        sl_depth = _depth_to_rgb(sl_out["depth"][0])
        ssl_depth = _depth_to_rgb(ssl_out["depth"][0])
        jtr_depth = _depth_to_rgb(jtr_out["depth"][0])
        if sample.get("depth") is not None:
            depth_label = _depth_to_rgb(sample["depth"])
        else:
            h, w = original.shape[:2]
            depth_label = np.zeros((h, w, 3), dtype=np.uint8)

        depth_row = np.concatenate([original, sl_depth, ssl_depth, jtr_depth, depth_label], axis=1)
        panel = np.concatenate([seg_row, depth_row], axis=0)

    cmp_dir = out_root / args.dataset / "compare" / time.strftime("%Y%m%d_%H%M%S")
    cmp_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(panel).save(cmp_dir / "vis_compare.png")

    summary = {
        "sample": {"index": idx, "id": sample.get("id")},
        "sample_index_source": index_source,
        "run_visual_indices": vis_indices,
        "include_depth_row": include_depth_row,
        "runs": {
            "sl": str(sl_run),
            "ssl": str(ssl_run),
            "jtr": str(jtr_run),
        },
        "final_metrics": {
            "sl": _read_final_metrics(sl_metrics),
            "ssl": _read_final_metrics(ssl_metrics),
            "jtr": _read_final_metrics(jtr_metrics),
        },
    }

    with (cmp_dir / "comparison_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved comparison image: {cmp_dir / 'vis_compare.png'}")
    print(f"Saved comparison metrics: {cmp_dir / 'comparison_metrics.json'}")


if __name__ == "__main__":
    main()
