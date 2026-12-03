
import pytest
import torch

from statistical_wake_sleep.evaluation import (
    plot_component_generations,
    plot_generations,
    plot_reconstructions,
)
from statistical_wake_sleep.models import WakeSleepModel


@pytest.fixture
def model() -> WakeSleepModel:
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.fixture
def validation_loader():
    torch.manual_seed(456)

    images = torch.randint(0, 2, (6, 1, 3, 4)).float()
    labels = torch.arange(6)

    return [(images, labels)]


def test_plot_reconstructions_creates_image(model, validation_loader, tmp_path):
    output = tmp_path / "reconstructions.png"

    model.train()

    path = plot_reconstructions(
        model,
        validation_loader,
        output,
        num_images=4,
        seed=17,
        device="cpu",
        image_shape=(1, 3, 4),
        checkpoint_label="Test model",
    )

    assert path.is_file()
    assert path.stat().st_size > 0
    assert model.training


def test_plot_generations_creates_image(model, tmp_path):
    output = tmp_path / "generations.png"

    path = plot_generations(
        model,
        output,
        num_images=7,
        columns=3,
        seed=18,
        device="cpu",
        image_shape=(1, 3, 4),
    )

    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_component_generations_creates_image(model, tmp_path):
    output = tmp_path / "component_generations.png"

    path = plot_component_generations(
        model,
        output,
        samples_per_component=2,
        columns=4,
        seed=19,
        device="cpu",
        image_shape=(1, 3, 4),
    )

    assert path.is_file()
    assert path.stat().st_size > 0


def test_reconstruction_rejects_incompatible_image_shape(
    model,
    validation_loader,
    tmp_path,
):
    with pytest.raises(ValueError, match="model expects 12"):
        plot_reconstructions(
            model,
            validation_loader,
            tmp_path / "invalid.png",
            image_shape=(1, 2, 2),
            device="cpu",
        )


def test_generations_are_reproducible(model, tmp_path):
    first = plot_generations(
        model,
        tmp_path / "first.png",
        num_images=4,
        columns=2,
        seed=123,
        device="cpu",
        image_shape=(1, 3, 4),
    )
    second = plot_generations(
        model,
        tmp_path / "second.png",
        num_images=4,
        columns=2,
        seed=123,
        device="cpu",
        image_shape=(1, 3, 4),
    )

    assert first.read_bytes() == second.read_bytes()
