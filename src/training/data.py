"""Load the prepared dataset with the same preprocessing as the API."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.api.config import CLASS_NAMES
from src.api.preprocessing import IMAGENET_MEAN, IMAGENET_STD, compute_image_stats, load_image

DATA_DIR = Path(os.getenv("ECOSORT_DATA_DIR", "data/trashnet"))


@dataclass
class Split:
    images: torch.Tensor  # uint8, [N, 3, 224, 224]
    labels: torch.Tensor  # int64, [N]
    stats: list[dict[str, float]]


def load_split(data_dir: Path, name: str, limit_per_class: int | None = None) -> Split:
    """Load a whole split in memory (about 150 kB per image)."""
    images, labels, stats = [], [], []
    for index, class_name in enumerate(CLASS_NAMES):
        paths = sorted((data_dir / name / class_name).glob("*"))[:limit_per_class]
        if not paths:
            raise FileNotFoundError(
                f"No image in {data_dir / name / class_name}: "
                "run python -m src.training.download_dataset first"
            )
        for path in paths:
            pixels = load_image(path.read_bytes())
            stats.append(compute_image_stats(pixels))
            # Lossless: load_image divides 8-bit values by 255.
            images.append(np.rint(pixels * 255).astype(np.uint8).transpose(2, 0, 1))
            labels.append(index)
    return Split(torch.from_numpy(np.stack(images)), torch.tensor(labels), stats)


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Turn uint8 images into model inputs, as to_model_input does in the API."""
    mean = torch.from_numpy(IMAGENET_MEAN).to(images.device).view(3, 1, 1)
    std = torch.from_numpy(IMAGENET_STD).to(images.device).view(3, 1, 1)
    return (images.float() / 255 - mean) / std


class AugmentedDataset(Dataset):
    """Apply a random transform to each image, each time it is read."""

    def __init__(self, split: Split, transform) -> None:
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.transform(self.split.images[index]), self.split.labels[index]
