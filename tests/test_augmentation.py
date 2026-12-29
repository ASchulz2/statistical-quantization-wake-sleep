from __future__ import annotations

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset

from statistical_wake_sleep.data.augmentation import (
    AugmentedImageDataset,
    RandomReflectionCrop,
    build_image_augmentation,
)
from statistical_wake_sleep.data.cifar10 import (
    CIFAR10Config,
    create_cifar10_dataloaders,
)
from statistical_wake_sleep.data.mnist import (
    DynamicBinarizationDataset,
    FixedBinarizationDataset,
    MNISTConfig,
    create_mnist_dataloaders,
)
from statistical_wake_sleep.experiment.cli import parse_arguments
from statistical_wake_sleep.experiment.config import ExperimentSettings


class TinyImageDataset(Dataset):
    def __init__(self, image: torch.Tensor, length: int = 4) -> None:
        self.image = image
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        return self.image.clone(), index


class TinyCIFAR10(Dataset):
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


class TinyMNIST(Dataset):
    def __init__(self, root, train, download, transform):
        self.length = 10 if train else 4

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        image = torch.zeros((1, 28, 28), dtype=torch.float32)
        image[:, 6:20, 8:18] = (index + 1) / 11.0
        return image, index


def test_disabled_augmentation_returns_none():
    assert build_image_augmentation() is None


def test_horizontal_flip_is_applied_with_probability_one():
    image = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    transform = build_image_augmentation(horizontal_flip_probability=1.0)
    assert transform is not None
    dataset = AugmentedImageDataset(TinyImageDataset(image, length=1), transform)

    actual, label = dataset[0]

    torch.testing.assert_close(actual, image.flip(-1))
    assert label == 0


def test_random_reflection_crop_preserves_shape_and_pixel_values():
    image = torch.arange(8 * 8, dtype=torch.float32).reshape(1, 8, 8)
    crop = RandomReflectionCrop(padding=2)

    torch.manual_seed(123)
    actual = crop(image)

    assert actual.shape == image.shape
    assert actual.min() >= image.min()
    assert actual.max() <= image.max()


@pytest.mark.parametrize("padding", [-1, True, 1.5])
def test_random_reflection_crop_rejects_invalid_padding(padding):
    with pytest.raises((TypeError, ValueError)):
        RandomReflectionCrop(padding)


def test_random_reflection_crop_rejects_padding_not_smaller_than_image():
    with pytest.raises(ValueError, match="smaller than"):
        RandomReflectionCrop(2)(torch.zeros(1, 2, 4))


def test_augmentation_builder_validates_options():
    with pytest.raises(ValueError, match="horizontal_flip_probability"):
        build_image_augmentation(horizontal_flip_probability=1.1)
    with pytest.raises(ValueError, match="random_crop_padding"):
        build_image_augmentation(random_crop_padding=-1)


def test_cifar10_augmentation_is_restricted_to_training_loader(monkeypatch, tmp_path):
    import statistical_wake_sleep.data.cifar10 as cifar10

    monkeypatch.setattr(cifar10.datasets, "CIFAR10", TinyCIFAR10)
    augmentation = build_image_augmentation(
        horizontal_flip_probability=1.0,
        random_crop_padding=4,
    )
    assert augmentation is not None
    loaders = create_cifar10_dataloaders(
        CIFAR10Config(
            data_dir=tmp_path,
            batch_size=2,
            validation_fraction=0.2,
            download=False,
            pin_memory=False,
        ),
        train_augmentation=augmentation,
    )

    assert isinstance(loaders.train.dataset, AugmentedImageDataset)
    assert isinstance(loaders.train.dataset.dataset, Subset)
    assert isinstance(loaders.validation.dataset, Subset)
    assert isinstance(loaders.codebook_initialization.dataset, Subset)

    images, _ = next(iter(loaders.train))
    assert images.shape == (2, 3, 32, 32)
    quantized_levels = (images + 1.0) * 127.5
    torch.testing.assert_close(
        quantized_levels,
        quantized_levels.round(),
        atol=2e-5,
        rtol=0.0,
    )


def test_mnist_augmentation_is_after_binarization_and_train_only(
    monkeypatch,
    tmp_path,
):
    import statistical_wake_sleep.data.mnist as mnist

    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)
    augmentation = build_image_augmentation(
        horizontal_flip_probability=1.0,
        random_crop_padding=2,
    )
    assert augmentation is not None
    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            batch_size=2,
            download=False,
            pin_memory=False,
        ),
        train_augmentation=augmentation,
    )

    assert isinstance(loaders.train.dataset, AugmentedImageDataset)
    assert isinstance(loaders.train.dataset.dataset, DynamicBinarizationDataset)
    assert isinstance(loaders.validation.dataset, FixedBinarizationDataset)
    assert isinstance(
        loaders.codebook_initialization.dataset,
        FixedBinarizationDataset,
    )

    images, _ = next(iter(loaders.train))
    assert images.shape == (2, 1, 28, 28)
    assert set(torch.unique(images).tolist()).issubset({0.0, 1.0})


def test_experiment_settings_store_and_validate_augmentation_options():
    settings = ExperimentSettings(
        horizontal_flip_probability=0.5,
        random_crop_padding=4,
    )
    assert settings.horizontal_flip_probability == 0.5
    assert settings.random_crop_padding == 4

    with pytest.raises(ValueError, match="horizontal_flip_probability"):
        ExperimentSettings(horizontal_flip_probability=1.5)
    with pytest.raises(ValueError, match="random_crop_padding"):
        ExperimentSettings(random_crop_padding=-1)


def test_cli_accepts_augmentation_options():
    config = parse_arguments(
        [
            "--horizontal-flip-probability",
            "0.5",
            "--random-crop-padding",
            "4",
        ]
    )
    assert config.settings.horizontal_flip_probability == 0.5
    assert config.settings.random_crop_padding == 4


def test_cli_rejects_invalid_flip_probability():
    with pytest.raises(SystemExit):
        parse_arguments(["--horizontal-flip-probability", "1.5"])
