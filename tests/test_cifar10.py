from __future__ import annotations

from PIL import Image
import pytest
import torch
from torch.utils.data import Dataset

import statistical_wake_sleep.data.cifar10 as cifar10
from statistical_wake_sleep.data import (
    CIFAR10Config,
    create_cifar10_dataloaders,
)


class TinyCIFAR10(Dataset):
    """Small deterministic substitute for torchvision.datasets.CIFAR10."""

    def __init__(self, root, train, download, transform):
        self.length = 10 if train else 4
        self.transform = transform

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        intensity = (index + 1) * 20
        image = Image.new("RGB", (32, 32), (intensity, intensity, intensity))
        if self.transform is not None:
            image = self.transform(image)
        return image, index


def test_create_cifar10_dataloaders_preserves_native_rgb_values(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(cifar10.datasets, "CIFAR10", TinyCIFAR10)

    loaders = create_cifar10_dataloaders(
        CIFAR10Config(
            data_dir=tmp_path,
            batch_size=3,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    assert len(loaders.train.dataset) == 8
    assert len(loaders.validation.dataset) == 2
    assert len(loaders.test.dataset) == 4

    images, labels = next(iter(loaders.train))
    assert images.shape == (3, 3, 32, 32)
    assert labels.shape == (3,)
    assert images.dtype == torch.float32
    assert images.min().item() >= -1.0
    assert images.max().item() <= 1.0

    # ToTensor + Normalize maps uint8 values to the 256-level [-1, 1] grid.
    quantized_levels = (images + 1.0) * 127.5
    torch.testing.assert_close(
        quantized_levels,
        quantized_levels.round(),
        atol=1e-5,
        rtol=0.0,
    )
    assert torch.unique(images).numel() > 2


def test_cifar10_splits_are_disjoint_and_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr(cifar10.datasets, "CIFAR10", TinyCIFAR10)
    config = CIFAR10Config(
        data_dir=tmp_path,
        validation_fraction=0.2,
        seed=42,
        download=False,
        pin_memory=False,
    )

    first = create_cifar10_dataloaders(config)
    second = create_cifar10_dataloaders(config)

    train_indices = set(first.train.dataset.indices)
    validation_indices = set(first.validation.dataset.indices)
    assert train_indices.isdisjoint(validation_indices)
    assert train_indices | validation_indices == set(range(10))
    assert first.train.dataset.indices == second.train.dataset.indices
    assert first.validation.dataset.indices == second.validation.dataset.indices


def test_cifar10_pixel_means_are_raw_intensity_means_in_unit_interval(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(cifar10.datasets, "CIFAR10", TinyCIFAR10)
    loaders = create_cifar10_dataloaders(
        CIFAR10Config(
            data_dir=tmp_path,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    train_indices = loaders.train.dataset.indices
    expected_mean = sum(
        ((index + 1) * 20) / 255.0
        for index in train_indices
    ) / len(train_indices)

    assert loaders.pixel_means.shape == (3072,)
    assert torch.all((loaders.pixel_means >= 0.0) & (loaders.pixel_means <= 1.0))
    torch.testing.assert_close(
        loaders.pixel_means,
        torch.full((3072,), expected_mean),
    )


def test_codebook_initialization_loader_uses_same_rgb_training_split(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(cifar10.datasets, "CIFAR10", TinyCIFAR10)
    loaders = create_cifar10_dataloaders(
        CIFAR10Config(
            data_dir=tmp_path,
            batch_size=4,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    assert (
        loaders.codebook_initialization.dataset.indices
        == loaders.train.dataset.indices
    )
    images, _ = next(iter(loaders.codebook_initialization))
    assert images.shape == (4, 3, 32, 32)
    assert images.min().item() < 0.0
    assert images.max().item() > 0.0


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_cifar10_config_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        CIFAR10Config(batch_size=batch_size)


@pytest.mark.parametrize(
    "fraction",
    [0.0, 1.0, -0.1, 1.1, float("nan")],
)
def test_cifar10_config_rejects_invalid_validation_fraction(fraction):
    with pytest.raises(ValueError, match="validation_fraction"):
        CIFAR10Config(validation_fraction=fraction)


def test_cifar10_config_rejects_invalid_seed():
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        CIFAR10Config(seed=-1)


def test_cifar10_config_rejects_invalid_worker_count():
    with pytest.raises(ValueError, match="num_workers"):
        CIFAR10Config(num_workers=-1)


def test_cifar10_config_rejects_invalid_pin_memory():
    with pytest.raises(TypeError, match="pin_memory"):
        CIFAR10Config(pin_memory="yes")
