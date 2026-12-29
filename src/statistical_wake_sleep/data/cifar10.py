"""Native RGB CIFAR-10 data loading for discretized logistic observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from statistical_wake_sleep.data.augmentation import (
    AugmentedImageDataset,
    ImageTransform,
)


@dataclass(frozen=True)
class CIFAR10Config:
    """Configuration for native 32 x 32 RGB CIFAR-10 data loading."""

    data_dir: str | Path = Path("data")
    batch_size: int = 128
    validation_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    download: bool = True
    pin_memory: bool | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")
        if (
            isinstance(self.validation_fraction, bool)
            or not isinstance(self.validation_fraction, (int, float))
            or not math.isfinite(self.validation_fraction)
            or not 0.0 < self.validation_fraction < 1.0
        ):
            raise ValueError(
                "validation_fraction must be strictly between 0 and 1."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative.")
        if (
            isinstance(self.num_workers, bool)
            or not isinstance(self.num_workers, int)
            or self.num_workers < 0
        ):
            raise ValueError("num_workers must be a nonnegative integer.")
        if not isinstance(self.download, bool):
            raise TypeError("download must be a boolean.")
        if self.pin_memory is not None and not isinstance(self.pin_memory, bool):
            raise TypeError("pin_memory must be a boolean or None.")
        if not isinstance(self.data_dir, (str, Path)) or not str(self.data_dir):
            raise ValueError("data_dir must be a non-empty path.")


@dataclass(frozen=True)
class CIFAR10DataLoaders:
    """Training, validation, and test loaders for RGB CIFAR-10 images.

    Observations are floating-point RGB tensors mapped to [-1, 1]. Pixel
    means are returned in [0, 1] for the discretized-logistic decoder's
    mean-initialization interface.
    """

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    pixel_means: Tensor
    codebook_initialization: DataLoader


def create_cifar10_dataloaders(
    config: CIFAR10Config | None = None,
    *,
    train_augmentation: ImageTransform | None = None,
) -> CIFAR10DataLoaders:
    """Create reproducible CIFAR-10 loaders with optional training augmentation.

    The official training split is divided into disjoint training and
    validation subsets. The image transform maps the original uint8 values
    exactly onto the 256-level lattice in [-1, 1]. Optional augmentation is
    applied only to the training loader, after this image transform.
    """
    config = config or CIFAR10Config()
    transform = transforms.Compose(
        (
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5),
            ),
        )
    )

    full_train_dataset = datasets.CIFAR10(
        root=str(config.data_dir),
        train=True,
        download=config.download,
        transform=transform,
    )
    dataset_size = len(full_train_dataset)
    if dataset_size < 2:
        raise ValueError("The training dataset must contain at least 2 samples.")

    validation_size = int(round(dataset_size * config.validation_fraction))
    validation_size = min(max(validation_size, 1), dataset_size - 1)

    split_generator = torch.Generator().manual_seed(config.seed)
    permutation = torch.randperm(
        dataset_size,
        generator=split_generator,
    ).tolist()

    validation_indices = permutation[:validation_size]
    training_indices = permutation[validation_size:]
    training_subset = Subset(full_train_dataset, training_indices)
    validation_subset = Subset(full_train_dataset, validation_indices)
    training_dataset = (
        AugmentedImageDataset(training_subset, train_augmentation)
        if train_augmentation is not None
        else training_subset
    )

    # Estimate means from the unaugmented RGB training subset. Convert the
    # signed normalized observations back to [0, 1] for decoder initialization.
    pixel_mean_generator = torch.Generator().manual_seed(
        config.seed + 4_000_000
    )
    pixel_mean_loader = DataLoader(
        training_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        generator=pixel_mean_generator,
    )

    pixel_sum: Tensor | None = None
    for images, _ in pixel_mean_loader:
        batch_sum = images.to(dtype=torch.float64).flatten(start_dim=1).sum(dim=0)
        if pixel_sum is None:
            pixel_sum = batch_sum
        else:
            pixel_sum += batch_sum

    if pixel_sum is None:
        raise RuntimeError("Cannot estimate pixel means from an empty dataset.")

    signed_means = pixel_sum / len(training_subset)
    pixel_means = ((signed_means + 1.0) / 2.0).to(dtype=torch.float32)

    full_test_dataset = datasets.CIFAR10(
        root=str(config.data_dir),
        train=False,
        download=config.download,
        transform=transform,
    )

    pin_memory = (
        torch.cuda.is_available()
        if config.pin_memory is None
        else config.pin_memory
    )
    common_loader_args = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": config.num_workers > 0,
    }

    codebook_generator = torch.Generator().manual_seed(
        config.seed + 6_000_000
    )
    codebook_loader = DataLoader(
        training_subset,
        shuffle=False,
        generator=codebook_generator,
        **common_loader_args,
    )

    training_generator = torch.Generator().manual_seed(
        config.seed + 3_000_000
    )
    train_loader = DataLoader(
        training_dataset,
        shuffle=True,
        generator=training_generator,
        **common_loader_args,
    )
    validation_loader = DataLoader(
        validation_subset,
        shuffle=False,
        **common_loader_args,
    )
    test_loader = DataLoader(
        full_test_dataset,
        shuffle=False,
        **common_loader_args,
    )

    return CIFAR10DataLoaders(
        train=train_loader,
        validation=validation_loader,
        test=test_loader,
        pixel_means=pixel_means,
        codebook_initialization=codebook_loader,
    )
