import pytest
import torch

from statistical_wake_sleep.evaluation import (
    plot_codebook_gaussians,
    plot_component_mean_decodings,
    plot_component_probability_generations,
    plot_prior_generation_comparison,
)
from statistical_wake_sleep.models import WakeSleepModel


@pytest.fixture
def model():
    torch.manual_seed(123)
    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_extended_visualizations_create_figures_and_restore_mode(
    model,
    tmp_path,
    initial_training_mode,
):
    model.train(initial_training_mode)

    plot_paths = {
        "prior_comparison": plot_prior_generation_comparison(
            model,
            tmp_path / "prior_comparison.png",
            num_images=5,
            columns=3,
            seed=46,
            image_shape=(3, 4),
            device="cpu",
        ),
        "component_means": plot_component_mean_decodings(
            model,
            tmp_path / "component_means.png",
            columns=3,
            image_shape=(3, 4),
            device="cpu",
        ),
        "component_probabilities": plot_component_probability_generations(
            model,
            tmp_path / "component_probabilities.png",
            samples_per_component=2,
            columns=3,
            seed=47,
            image_shape=(3, 4),
            device="cpu",
        ),
        "codebook": plot_codebook_gaussians(
            model,
            tmp_path / "codebook.png",
            device="cpu",
        ),
    }

    assert model.training is initial_training_mode

    assert set(plot_paths) == {
        "prior_comparison",
        "component_means",
        "component_probabilities",
        "codebook",
    }

    for path in plot_paths.values():
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.suffix == ".png"


def test_codebook_plot_requires_two_dimensional_latent_space(tmp_path):
    model = WakeSleepModel(
        num_components=3,
        latent_dim=3,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )

    with pytest.raises(ValueError, match="two-dimensional latent space"):
        plot_codebook_gaussians(
            model,
            tmp_path / "invalid.png",
            device="cpu",
        )


@pytest.mark.parametrize("num_images", [0, -1, True, 1.5])
def test_prior_comparison_rejects_invalid_sample_count(
    model,
    tmp_path,
    num_images,
):
    with pytest.raises(ValueError, match="num_images"):
        plot_prior_generation_comparison(
            model,
            tmp_path / "invalid.png",
            num_images=num_images,
            device="cpu",
        )


@pytest.mark.parametrize("samples_per_component", [0, -1, True, 1.5])
def test_component_probability_plot_rejects_invalid_sample_count(
    model,
    tmp_path,
    samples_per_component,
):
    with pytest.raises(ValueError, match="samples_per_component"):
        plot_component_probability_generations(
            model,
            tmp_path / "invalid.png",
            samples_per_component=samples_per_component,
            device="cpu",
        )
