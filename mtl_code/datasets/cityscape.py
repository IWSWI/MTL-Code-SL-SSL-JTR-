from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class CityscapesDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_size: tuple[int, int] = (512, 1024),
        use_semseg: bool = True,
        use_depth: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.use_semseg = use_semseg
        self.use_depth = use_depth

        # Prepared layout
        self.image_dir = self.root / "images" / split
        self.semseg_dir = self.root / "semseg" / split
        self.depth_dir = self.root / "depth" / split

        # Raw Cityscapes layout
        self.raw_image_dir = self.root / "leftImg8bit" / split
        self.raw_semseg_dir = self.root / "gtFine" / split
        self.raw_depth_dir = self.root / "disparity" / split

        self.use_raw_layout = self.raw_image_dir.exists()

        if self.use_raw_layout:
            self.image_paths = sorted(self.raw_image_dir.glob("*/*_leftImg8bit.png"))
        else:
            self.image_paths = sorted(self.image_dir.glob("*.png"))
            if not self.image_paths:
                self.image_paths = sorted(self.image_dir.glob("*.jpg"))

        self.image_tf = transforms.Compose(
            [
                transforms.Resize(image_size, antialias=True),
                transforms.ToTensor(),
            ]
        )
        self.mask_tf = transforms.Resize(image_size, interpolation=transforms.InterpolationMode.NEAREST)
        self.labelid_to_trainid = self._build_labelid_to_trainid()

    @staticmethod
    def _build_labelid_to_trainid() -> torch.Tensor:
        lut = torch.full((256,), 255, dtype=torch.long)
        mapping = {
            7: 0,   # road
            8: 1,   # sidewalk
            11: 2,  # building
            12: 3,  # wall
            13: 4,  # fence
            17: 5,  # pole
            19: 6,  # traffic light
            20: 7,  # traffic sign
            21: 8,  # vegetation
            22: 9,  # terrain
            23: 10, # sky
            24: 11, # person
            25: 12, # rider
            26: 13, # car
            27: 14, # truck
            28: 15, # bus
            31: 16, # train
            32: 17, # motorcycle
            33: 18, # bicycle
        }
        for k, v in mapping.items():
            lut[k] = v
        return lut

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_mask(self, path: Path) -> torch.Tensor:
        mask = Image.open(path)
        mask = self.mask_tf(mask)
        mask_t = torch.as_tensor(np.array(mask), dtype=torch.long)
        # Cityscapes gtFine_labelIds -> trainIds [0..18], others -> 255(ignore).
        mask_t = self.labelid_to_trainid[mask_t.clamp(0, 255)]
        return mask_t

    def _load_depth(self, path: Path) -> torch.Tensor:
        depth = Image.open(path)
        depth = self.mask_tf(depth)
        depth_t = torch.as_tensor(np.array(depth), dtype=torch.float32)
        # Raw Cityscapes disparity is typically encoded as 16-bit fixed point.
        # Scale down to a numerically stable range for regression loss.
        if float(depth_t.max().item()) > 255.0:
            depth_t = depth_t / 256.0
        if depth_t.ndim == 2:
            depth_t = depth_t.unsqueeze(0)
        return depth_t

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image_path = self.image_paths[idx]

        if self.use_raw_layout:
            city = image_path.parent.name
            stem = image_path.stem.replace("_leftImg8bit", "")
            sample_id = f"{city}/{stem}"
            semseg_path = self.raw_semseg_dir / city / f"{stem}_gtFine_labelIds.png"
            depth_path = self.raw_depth_dir / city / f"{stem}_disparity.png"
        else:
            stem = image_path.stem
            sample_id = stem
            semseg_path = self.semseg_dir / f"{stem}.png"
            depth_path = self.depth_dir / f"{stem}.png"

        image = Image.open(image_path).convert("RGB")
        sample: dict[str, Any] = {
            "image": self.image_tf(image),
            "id": sample_id,
            "dataset": "cityscapes",
        }

        has_semseg_gt = False
        has_depth_gt = False

        if self.use_semseg and semseg_path.exists():
            sample["semseg"] = self._load_mask(semseg_path)
            has_semseg_gt = True
        else:
            sample["semseg"] = None

        if self.use_depth and depth_path.exists():
            sample["depth"] = self._load_depth(depth_path)
            has_depth_gt = True
        else:
            sample["depth"] = None

        sample["has_semseg_gt"] = has_semseg_gt
        sample["has_depth_gt"] = has_depth_gt
        return sample
