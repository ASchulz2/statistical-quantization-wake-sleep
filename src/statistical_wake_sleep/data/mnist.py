
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


class DynamicBinarizationDataset(Dataset):
    """Apply a fresh Bernoulli binarization whenever an image is accessed."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.dataset[index]

        if not isinstance(image, Tensor):
            raise TypeError("The underlying dataset must return tensor images.")

        image = image.to(dtype=torch.float32)
        binary_image = torch.bernoulli(image)

        return binary_image, label


class FixedBinarizationDataset(Dataset):
    """Apply deterministic, index-specific Bernoulli binarization."""

    def __init__(self, dataset: Dataset, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer.")
        if seed < 0:
            raise ValueError("seed must be nonnegative.")

        self.dataset = dataset
        self.seed = seed

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.dataset[index]

        if not isinstance(image, Tensor):
            raise TypeError("The underlying dataset must return tensor images.")

        image = image.to(dtype=torch.float32)

        generator = torch.Generator()
        generator.manual_seed(self.seed + int(index))

        binary_image = torch.bernoulli(image, generator=generator)

        return binary_image, label


@dataclass(frozen=True)
class MNISTConfig:
    """Configuration for the supported 28x28 grayscale image datasets."""

    data_dir: str | Path = Path("data")
    batch_size: int = 128
    validation_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 0
    download: bool = True
    pin_memory: bool | None = None
    dataset: Literal["MNIST", "FashionMNIST", "CIFAR10"] = "MNIST"

    def __post_init__(self) -> None:
        if self.dataset not in {"MNIST", "FashionMNIST", "CIFAR10"}:
            raise ValueError(
                "dataset must be MNIST, FashionMNIST, or CIFAR10."
            )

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
class MNISTDataLoaders:
    """Training, validation, and test DataLoaders."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    pixel_means: Tensor
    codebook_initialization: DataLoader


def create_mnist_dataloaders(
    config: MNISTConfig | None = None,
) -> MNISTDataLoaders:
    """Create reproducible loaders for MNIST, Fashion-MNIST, or CIFAR-10.

    CIFAR-10 images are converted from RGB to grayscale and resized to
    28x28 before tensor conversion. All datasets then use dynamic Bernoulli
    binarization for training and fixed, deterministic binarization for
    validation, test, and codebook initialization.
    """
    config = config or MNISTConfig()
    root = str(config.data_dir)
    dataset_class = {
        "MNIST": datasets.MNIST,
        "FashionMNIST": datasets.FashionMNIST,
        "CIFAR10": datasets.CIFAR10,
    }[config.dataset]

    if config.dataset == "CIFAR10":
        transform = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=1),
                transforms.Resize((28, 28)),
                transforms.ToTensor(),
            ]
        )
    else:
        transform = transforms.ToTensor()

    full_train_dataset = dataset_class(
        root=root,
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

    # Estimate Bernoulli pixel probabilities from the raw grayscale
    # training images, before dynamic binarization.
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
        flattened_images = images.to(dtype=torch.float64).flatten(
            start_dim=1
        )
        batch_sum = flattened_images.sum(dim=0)

        if pixel_sum is None:
            pixel_sum = batch_sum
        else:
            pixel_sum += batch_sum

    if pixel_sum is None:
        raise RuntimeError("Cannot estimate pixel means from an empty dataset.")

    pixel_means = (
        pixel_sum / len(training_subset)
    ).to(dtype=torch.float32)

    training_dataset = DynamicBinarizationDataset(training_subset)
    validation_dataset = FixedBinarizationDataset(
        validation_subset,
        seed=config.seed + 1_000_000,
    )

    full_test_dataset = dataset_class(
        root=root,
        train=False,
        download=config.download,
        transform=transform,
    )

    test_dataset = FixedBinarizationDataset(
        full_test_dataset,
        seed=config.seed + 2_000_000,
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

    codebook_initialization_dataset = FixedBinarizationDataset(
        training_subset,
        seed=config.seed + 5_000_000,
    )

    codebook_initialization_generator = torch.Generator().manual_seed(
        config.seed + 6_000_000
    )

    codebook_initialization_loader = DataLoader(
        codebook_initialization_dataset,
        shuffle=False,
        generator=codebook_initialization_generator,
        **common_loader_args,
    )

    training_generator = torch.Generator().manual_seed(config.seed + 3_000_000)

    train_loader = DataLoader(
        training_dataset,
        shuffle=True,
        generator=training_generator,
        **common_loader_args,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_loader_args,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_loader_args,
    )

    return MNISTDataLoaders(
        train=train_loader,
        validation=validation_loader,
        test=test_loader,
        pixel_means=pixel_means,
        codebook_initialization=codebook_initialization_loader,
    )
