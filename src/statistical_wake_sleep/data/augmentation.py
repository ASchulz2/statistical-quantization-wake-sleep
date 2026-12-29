"""Reusable image augmentation for training datasets."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision import transforms


class RandomReflectionCrop:
    """Randomly crop back to the original size after reflection padding."""

    def __init__(self, padding: int) -> None:
        if isinstance(padding, bool) or not isinstance(padding, int):
            raise TypeError("padding must be an integer.")
        if padding < 0:
            raise ValueError("padding must be nonnegative.")
        self.padding = padding

    def __call__(self, image: Tensor) -> Tensor:
        if not isinstance(image, Tensor) or image.ndim != 3:
            raise TypeError("RandomReflectionCrop expects a CHW image tensor.")
        if self.padding == 0:
            return image

        height, width = image.shape[-2:]
        if self.padding >= height or self.padding >= width:
            raise ValueError(
                "Reflection padding must be smaller than both image dimensions."
            )

        padded = F.pad(
            image,
            (self.padding, self.padding, self.padding, self.padding),
            mode="reflect",
        )
        max_offset = 2 * self.padding
        top = int(torch.randint(0, max_offset + 1, ()).item())
        left = int(torch.randint(0, max_offset + 1, ()).item())
        return padded[:, top : top + height, left : left + width]


ImageTransform = Callable[[Tensor], Tensor]


def build_image_augmentation(
    *,
    horizontal_flip_probability: float = 0.0,
    random_crop_padding: int = 0,
) -> ImageTransform | None:
    """Build optional tensor-image augmentation, or return ``None`` if disabled.

    Operations preserve the input image shape and are intended for training
    datasets only. Randomness is drawn from PyTorch's RNG and is therefore
    included in the experiment checkpoint RNG state.
    """
    if (
        isinstance(horizontal_flip_probability, bool)
        or not isinstance(horizontal_flip_probability, (int, float))
        or not math.isfinite(horizontal_flip_probability)
        or not 0.0 <= horizontal_flip_probability <= 1.0
    ):
        raise ValueError(
            "horizontal_flip_probability must be finite and in [0, 1]."
        )
    if isinstance(random_crop_padding, bool) or not isinstance(
        random_crop_padding, int
    ):
        raise TypeError("random_crop_padding must be an integer.")
    if random_crop_padding < 0:
        raise ValueError("random_crop_padding must be nonnegative.")

    operations: list[Callable[[Tensor], Tensor]] = []
    if horizontal_flip_probability > 0.0:
        operations.append(
            transforms.RandomHorizontalFlip(p=horizontal_flip_probability)
        )
    if random_crop_padding > 0:
        operations.append(RandomReflectionCrop(random_crop_padding))
    return transforms.Compose(operations) if operations else None


class AugmentedImageDataset(Dataset):
    """Apply an image transform to samples from a ``(image, label)`` dataset."""

    def __init__(self, dataset: Dataset, transform: ImageTransform) -> None:
        if not callable(transform):
            raise TypeError("transform must be callable.")
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, Any]:
        image, label = self.dataset[index]
        if not isinstance(image, Tensor):
            raise TypeError("The underlying dataset must return tensor images.")
        augmented_image = self.transform(image)
        if not isinstance(augmented_image, Tensor):
            raise TypeError("The augmentation transform must return a tensor.")
        return augmented_image, label


__all__ = [
    "AugmentedImageDataset",
    "ImageTransform",
    "RandomReflectionCrop",
    "build_image_augmentation",
]
