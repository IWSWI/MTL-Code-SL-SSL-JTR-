from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.common import TrainConfig, run_experiment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SSL method")
    p.add_argument("--dataset", choices=["cityscapes"], default="cityscapes")
    p.add_argument("--data-root", default=None)
    p.add_argument("--num-classes", type=int, default=19)
    p.add_argument("--backbone", choices=["resnet18", "resnet34"], default="resnet34")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--partial-seg-only-ratio", type=float, default=0.0)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seg-weight", type=float, default=1.0)
    p.add_argument("--depth-weight", type=float, default=1.0)
    p.add_argument("--lambda-u-seg", type=float, default=1.0)
    p.add_argument("--lambda-u-depth", type=float, default=1.0)
    p.add_argument("--seg-conf-threshold", type=float, default=0.7)
    p.add_argument("--depth-conf-threshold", type=float, default=0.3)
    p.add_argument("--depth-conf-alpha", type=float, default=4.0)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--image-h", type=int, default=None)
    p.add_argument("--image-w", type=int, default=None)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        method="ssl",
        dataset=args.dataset,
        data_root=args.data_root,
        num_classes=args.num_classes,
        backbone=args.backbone,
        pretrained=args.pretrained,
        freeze_bn=args.freeze_bn,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        log_interval=args.log_interval,
        partial_seg_only_ratio=args.partial_seg_only_ratio,
        out_dir=args.out_dir,
        seed=args.seed,
        seg_weight=args.seg_weight,
        depth_weight=args.depth_weight,
        lambda_u_seg=args.lambda_u_seg,
        lambda_u_depth=args.lambda_u_depth,
        seg_conf_threshold=args.seg_conf_threshold,
        depth_conf_threshold=args.depth_conf_threshold,
        depth_conf_alpha=args.depth_conf_alpha,
        ema_decay=args.ema_decay,
        image_h=args.image_h,
        image_w=args.image_w,
        amp=args.amp,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
