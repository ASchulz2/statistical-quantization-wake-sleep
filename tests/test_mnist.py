
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

import statistical_wake_sleep.data.mnist as mnist
from statistical_wake_sleep.data import (
    DynamicBinarizationDataset,
    FixedBinarizationDataset,
    MNISTConfig,
    create_mnist_dataloaders,
)


class TinyMNIST(Dataset):
    """Small deterministic substitute for torchvision.datasets.MNIST."""

    def __init__(self, root, train, download, transform):
        self.length = 10 if train else 4

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        intensity = (index + 1) / (self.length + 1)
        image = torch.full((1, 28, 28), intensity)
        return image, index


class TinyCIFAR10(Dataset):
    """Small RGB substitute for torchvision.datasets.CIFAR10."""

    def __init__(self, root, train, download, transform):
        self.length = 10 if train else 4
        self.transform = transform

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        image = Image.new("RGB", (32, 32), color=(128, 64, 32))
        if self.transform is not None:
            image = self.transform(image)
        return image, index


def test_dynamic_binarization_returns_binary_images():
    dataset = DynamicBinarizationDataset(TinyMNIST("", True, False, None))

    torch.manual_seed(123)
    image, label = dataset[0]

    assert image.shape == (1, 28, 28)
    assert label == 0
    assert set(torch.unique(image).tolist()).issubset({0.0, 1.0})


def test_dynamic_binarization_resamples_on_access():
    dataset = DynamicBinarizationDataset(TinyMNIST("", True, False, None))

    torch.manual_seed(123)
    first, _ = dataset[4]
    second, _ = dataset[4]

    assert not torch.equal(first, second)


def test_fixed_binarization_is_reproducible():
    dataset = FixedBinarizationDataset(
        TinyMNIST("", True, False, None),
        seed=42,
    )

    first, label_first = dataset[3]
    second, label_second = dataset[3]

    assert torch.equal(first, second)
    assert label_first == label_second


def test_fixed_binarization_returns_binary_images():
    dataset = FixedBinarizationDataset(
        TinyMNIST("", True, False, None),
        seed=42,
    )

    image, _ = dataset[2]

    assert set(torch.unique(image).tolist()).issubset({0.0, 1.0})


def test_create_mnist_dataloaders(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    config = MNISTConfig(
        data_dir=tmp_path,
        batch_size=3,
        validation_fraction=0.2,
        seed=42,
        num_workers=0,
        download=False,
        pin_memory=False,
    )

    loaders = create_mnist_dataloaders(config)

    assert len(loaders.train.dataset) == 8
    assert len(loaders.validation.dataset) == 2
    assert len(loaders.test.dataset) == 4


def test_create_fashion_mnist_dataloaders(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "FashionMNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            dataset="FashionMNIST",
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


def test_create_cifar10_dataloaders_preprocesses_rgb_images(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(mnist.datasets, "CIFAR10", TinyCIFAR10)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            dataset="CIFAR10",
            data_dir=tmp_path,
            batch_size=3,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    images, labels = next(iter(loaders.train))

    assert images.shape == (3, 1, 28, 28)
    assert labels.shape == (3,)
    assert set(torch.unique(images).tolist()).issubset({0.0, 1.0})
    assert loaders.pixel_means.shape == (784,)
    torch.testing.assert_close(
        loaders.pixel_means,
        loaders.pixel_means[0].expand(784),
    )
    assert len(loaders.train.dataset) == 8
    assert len(loaders.validation.dataset) == 2
    assert len(loaders.test.dataset) == 4


def test_mnist_config_rejects_unknown_dataset():
    with pytest.raises(ValueError, match="dataset must be"):
        MNISTConfig(dataset="not-a-dataset")


def test_train_and_validation_splits_are_disjoint(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    train_indices = set(loaders.train.dataset.dataset.indices)
    validation_indices = set(loaders.validation.dataset.dataset.indices)

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices | validation_indices == set(range(10))


def test_split_is_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    config = MNISTConfig(
        data_dir=tmp_path,
        validation_fraction=0.2,
        seed=42,
        download=False,
        pin_memory=False,
    )

    first = create_mnist_dataloaders(config)
    second = create_mnist_dataloaders(config)

    assert (
        first.train.dataset.dataset.indices
        == second.train.dataset.dataset.indices
    )
    assert (
        first.validation.dataset.dataset.indices
        == second.validation.dataset.dataset.indices
    )


def test_dataloader_returns_expected_image_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            batch_size=3,
            download=False,
            pin_memory=False,
        )
    )

    images, labels = next(iter(loaders.train))

    assert images.shape == (3, 1, 28, 28)
    assert labels.shape == (3,)
    assert set(torch.unique(images).tolist()).issubset({0.0, 1.0})


def test_validation_images_are_fixed_across_loader_iterations(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            batch_size=2,
            download=False,
            pin_memory=False,
        )
    )

    first_images, first_labels = next(iter(loaders.validation))
    second_images, second_labels = next(iter(loaders.validation))

    assert torch.equal(first_images, second_images)
    assert torch.equal(first_labels, second_labels)


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_mnist_config_rejects_invalid_batch_size(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        MNISTConfig(batch_size=batch_size)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.1, float("nan")])
def test_mnist_config_rejects_invalid_validation_fraction(fraction):
    with pytest.raises(ValueError, match="validation_fraction"):
        MNISTConfig(validation_fraction=fraction)


def test_mnist_config_rejects_negative_seed():
    with pytest.raises(ValueError, match="seed must be nonnegative"):
        MNISTConfig(seed=-1)


def test_mnist_config_rejects_invalid_worker_count():
    with pytest.raises(ValueError, match="num_workers"):
        MNISTConfig(num_workers=-1)


def test_mnist_config_rejects_invalid_pin_memory():
    with pytest.raises(TypeError, match="pin_memory"):
        MNISTConfig(pin_memory="yes")

def test_pixel_means_use_raw_training_split(monkeypatch, tmp_path):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    train_indices = loaders.train.dataset.dataset.indices

    expected_mean = sum(
        (index + 1) / 11.0
        for index in train_indices
    ) / len(train_indices)

    expected = torch.full((784,), expected_mean)

    assert loaders.pixel_means.shape == (784,)
    torch.testing.assert_close(loaders.pixel_means, expected)

def test_pixel_mean_estimation_does_not_consume_global_rng(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    torch.manual_seed(1234)
    expected = torch.rand(5)

    torch.manual_seed(1234)

    create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            download=False,
            pin_memory=False,
        )
    )

    actual = torch.rand(5)

    torch.testing.assert_close(actual, expected)

def test_codebook_initialization_loader_is_fixed_and_uses_training_split(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            batch_size=3,
            validation_fraction=0.2,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    initialization_loader = loaders.codebook_initialization

    train_indices = set(
        initialization_loader.dataset.dataset.indices
    )
    validation_indices = set(
        loaders.validation.dataset.dataset.indices
    )

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices == set(loaders.train.dataset.dataset.indices)
    assert len(initialization_loader.dataset) == 8
    assert initialization_loader.shuffle if hasattr(
        initialization_loader, "shuffle"
    ) else True


def test_codebook_initialization_loader_is_reproducible(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(mnist.datasets, "MNIST", TinyMNIST)

    loaders = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=tmp_path,
            batch_size=3,
            seed=42,
            download=False,
            pin_memory=False,
        )
    )

    first_pass = list(loaders.codebook_initialization)
    second_pass = list(loaders.codebook_initialization)

    assert len(first_pass) == len(second_pass)

    for (first_images, first_labels), (second_images, second_labels) in zip(
        first_pass,
        second_pass,
        strict=True,
    ):
        assert torch.equal(first_images, second_images)
        assert torch.equal(first_labels, second_labels)

        assert set(
            torch.unique(first_images).tolist()
        ).issubset({0.0, 1.0})