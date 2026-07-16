from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def weather_augmentation(image: np.ndarray) -> np.ndarray:
    """Randomly simulate fog, rain, darkness or normal conditions."""
    choice = np.random.choice(["clear", "fog", "rain", "night"])

    if choice == "fog":
        fog = np.full_like(image, 220)
        alpha = np.random.uniform(0.18, 0.42)
        image = cv2.addWeighted(image, 1.0 - alpha, fog, alpha, 0)

    elif choice == "rain":
        rain = image.copy()
        h, w = rain.shape[:2]
        for _ in range(np.random.randint(80, 180)):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            length = np.random.randint(8, 22)
            cv2.line(rain, (x, y), (x + 3, min(h - 1, y + length)), (180, 180, 180), 1)
        image = cv2.addWeighted(image, 0.85, rain, 0.15, 0)
        image = cv2.GaussianBlur(image, (3, 3), 0)

    elif choice == "night":
        gamma = np.random.uniform(1.7, 2.5)
        image = ((image / 255.0) ** gamma * 255.0).astype(np.uint8)

    return image


class LaneDataset(Dataset):
    """
    Directory format:
      dataset/
        images/train/*.jpg
        masks/train/*.png
        images/val/*.jpg
        masks/val/*.png

    Image and mask files must have matching stems.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        size: Tuple[int, int] = (512, 288),
        augment: bool = False,
    ):
        self.root = Path(root)
        self.image_dir = self.root / "images" / split
        self.mask_dir = self.root / "masks" / split
        self.size = size
        self.augment = augment

        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        self.images = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in extensions)
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / f"{image_path.stem}.png"

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"Missing image or mask for {image_path.stem}")

        if self.augment:
            image = weather_augmentation(image)

        image = cv2.resize(image, self.size)
        mask = cv2.resize(mask, self.size, interpolation=cv2.INTER_NEAREST)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = torch.from_numpy(image).float().permute(2, 0, 1) / 255.0
        mask_tensor = torch.from_numpy((mask > 127).astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor
