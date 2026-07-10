from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .labels import build_label_to_index, remap_label


class ExpressionCsvDataset(Dataset):
    """CSV format: relative_path,label"""

    def __init__(
        self,
        csv_path: str | Path,
        image_root: str | Path,
        class_names: list[str],
        label_remap: dict[str, str],
        input_size: int,
        train: bool,
        mean: list[float],
        std: list[float],
    ) -> None:
        self.image_root = Path(image_root)
        self.label_to_index = build_label_to_index(class_names)
        self.samples = self._read_samples(Path(csv_path), label_remap)
        self.transform = self._build_transform(input_size, train, mean, std)

    def _read_samples(self, csv_path: Path, label_remap: dict[str, str]) -> list[tuple[Path, int]]:
        samples: list[tuple[Path, int]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mapped = remap_label(row["label"], label_remap)
                samples.append((self.image_root / row["relative_path"], self.label_to_index[mapped]))
        return samples

    @staticmethod
    def _build_transform(input_size: int, train: bool, mean: list[float], std: list[float]):
        if train:
            return transforms.Compose(
                [
                    transforms.Resize((input_size, input_size)),
                    transforms.RandomRotation(degrees=8),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.25, contrast=0.25),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self.samples]

    @property
    def paths(self) -> list[Path]:
        return [path for path, _ in self.samples]
