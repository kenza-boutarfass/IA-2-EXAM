"""Datasets PyTorch, transformations normalisées et DataLoaders reproductibles (C4, C9)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.vision.data_pipeline import CANONICAL_8_CLASSES

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_class_mappings(
    classes: Sequence[str] = CANONICAL_8_CLASSES,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Retourne les dictionnaires bidirectionnels `class_to_idx` et `idx_to_class`."""
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    idx_to_class = {idx: name for idx, name in enumerate(classes)}
    return class_to_idx, idx_to_class


def build_transforms(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Construit le pipeline de transformations d'images (augmentation forte à l'entraînement uniquement).

    Les augmentations géométriques et photométriques réduisent le biais d'éclairage/cadrage européen
    pour améliorer la généralisation vers les photos de la médina de Fès.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05)],
                    p=0.7,
                ),
                transforms.RandomRotation(degrees=12),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    resize_target = int(round(image_size * 1.14))
    return transforms.Compose(
        [
            transforms.Resize(resize_target),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class AHEManifestDataset(Dataset[Tuple[torch.Tensor, int]]):
    """Dataset PyTorch lisant strictement un sous-ensemble (`train`, `val` ou `test`) du manifeste C4."""

    def __init__(
        self,
        manifest_csv: Path,
        images_root: Path,
        split: str,
        image_size: int = 224,
        is_train: Optional[bool] = None,
        classes: Sequence[str] = CANONICAL_8_CLASSES,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Split invalide : {split!r}. Attendu : 'train', 'val' ou 'test'.")
        if not manifest_csv.exists():
            raise FileNotFoundError(f"Manifeste CSV introuvable : {manifest_csv}")

        self.manifest_csv = manifest_csv
        self.images_root = images_root
        self.split = split
        self.classes = tuple(classes)
        self.class_to_idx, self.idx_to_class = build_class_mappings(self.classes)
        use_train_aug = (split == "train") if is_train is None else is_train
        self.transform = build_transforms(image_size=image_size, is_train=use_train_aug)

        self.samples: List[Tuple[Path, int, str]] = []
        with manifest_csv.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row["split"] != split:
                    continue
                label_name = row["label"]
                if label_name not in self.class_to_idx:
                    continue
                img_path = images_root / row["relative_path"]
                self.samples.append((img_path, self.class_to_idx[label_name], row["relative_path"]))

        if not self.samples:
            raise ValueError(f"Aucun échantillon trouvé pour le split={split!r} dans {manifest_csv}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, target_idx, _ = self.samples[index]
        with Image.open(img_path) as pil_img:
            rgb = pil_img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, target_idx


def create_seeded_dataloader(
    dataset: Dataset[Tuple[torch.Tensor, int]],
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
) -> DataLoader[Tuple[torch.Tensor, int]]:
    """Construit un `DataLoader` avec générateur PyTorch fixé pour garantir l'ordre des batchs (C9)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
