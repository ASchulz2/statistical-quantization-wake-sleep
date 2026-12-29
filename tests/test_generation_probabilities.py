from __future__ import annotations

from pathlib import Path

import pytest
import torch

from statistical_wake_sleep.evaluation.samples import (
    _sample_scaled_prior_latents,
    plot_generation_comparison,
    plot_spatial_component_mean_decodings,
    plot_spatial_prior_map_generations,
)
from statistical_wake_sleep.models import WakeSleepModel


def _small_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=4,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
        recognition_activation="tanh",
        decoder_activation="tanh",
    )


def _spatial_pixelcnn_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=49,
        latent_dim=128,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )


def test_standard_deviation_scale_changes_only_latent_spread() -> None:
    model = _small_model()

    samples_by_scale = {}
    for scale in (0.0, 1.0, 2.0):
        generator = torch.Generator(device="cpu").manual_seed(17)
        samples_by_scale[scale] = _sample_scaled_prior_latents(
            model,
            12,
            scale,
            generator=generator,
        )

    indices_zero, latents_zero, shared_latents_zero = samples_by_scale[0.0]
    indices_one, latents_one, shared_latents_one = samples_by_scale[1.0]
    indices_two, latents_two, shared_latents_two = samples_by_scale[2.0]

    assert shared_latents_zero is None
    assert shared_latents_one is None
    assert shared_latents_two is None
    assert torch.equal(indices_zero, indices_one)
    assert torch.equal(indices_one, indices_two)

    component_means = model.generative.codebook.means[indices_zero]
    assert torch.equal(latents_zero, component_means)
    assert torch.allclose(
        latents_two - component_means,
        2.0 * (latents_one - component_means),
    )


@pytest.mark.parametrize("scale", [-1.0, float("nan"), float("inf"), True])
def test_generation_rejects_invalid_standard_deviation_scale(
    tmp_path: Path,
    scale: float,
) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        plot_generation_comparison(
            _small_model(),
            tmp_path / "invalid.png",
            num_images=2,
            standard_deviation_scale=scale,
            device="cpu",
            image_shape=(1, 2, 2),
        )


def test_plot_generation_comparison_saves_samples_and_probabilities(
    tmp_path: Path,
) -> None:
    model = _small_model()
    output_path = tmp_path / "generation_comparison.png"

    result = plot_generation_comparison(
        model,
        output_path,
        num_images=3,
        columns=2,
        seed=23,
        standard_deviation_scale=0.5,
        device="cpu",
        image_shape=(1, 2, 2),
        checkpoint_label="test",
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert model.training is True



def test_plot_spatial_component_mean_decodings_pairs_maps_with_probabilities(
    tmp_path: Path,
) -> None:
    model = _spatial_pixelcnn_model()
    output_path = tmp_path / "spatial_component_mean_decodings.png"

    result = plot_spatial_component_mean_decodings(
        model,
        output_path,
        num_maps=2,
        columns=2,
        seed=31,
        device="cpu",
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert model.training is True


def test_plot_spatial_prior_map_generations_shows_sampled_maps_and_images(
    tmp_path: Path,
) -> None:
    model = _spatial_pixelcnn_model()
    output_path = tmp_path / "spatial_prior_map_generations.png"

    result = plot_spatial_prior_map_generations(
        model,
        output_path,
        num_images=2,
        columns=2,
        seed=37,
        standard_deviation_scale=0.5,
        device="cpu",
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert model.training is True


def test_spatial_prior_map_plots_require_pixelcnn_spatial_model(
    tmp_path: Path,
) -> None:
    model = _small_model()

    with pytest.raises(ValueError, match="spatial codebook.*PixelCNN"):
        plot_spatial_component_mean_decodings(
            model,
            tmp_path / "invalid_component_means.png",
            device="cpu",
        )

    with pytest.raises(ValueError, match="spatial codebook.*PixelCNN"):
        plot_spatial_prior_map_generations(
            model,
            tmp_path / "invalid_prior_generations.png",
            device="cpu",
        )
