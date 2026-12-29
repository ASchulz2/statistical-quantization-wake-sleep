from __future__ import annotations

import numpy as np
import torch

from statistical_wake_sleep.evaluation import (
    plot_component_mean_decodings,
    plot_generation_comparison,
    plot_generations,
    plot_reconstructions,
    plot_spatial_component_mean_decodings,
    plot_spatial_prior_map_generations,
)
from statistical_wake_sleep.evaluation.samples import _image_array
from statistical_wake_sleep.models import WakeSleepModel


def _rgb_spatial_pixelcnn_model(
    categorical_prior: str = "pixelcnn",
) -> WakeSleepModel:
    return WakeSleepModel(
        num_components=64,
        latent_dim=2,
        observation_dim=3072,
        recognition_hidden_dims=(16,),
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        recognition_conv_channels=(16, 32, 2),
        decoder_conv_channels=(2, 32, 16),
        categorical_prior=categorical_prior,
        prior_hidden_channels=4,
        prior_layers=1,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=2,
    )


def test_signed_rgb_image_array_is_mapped_to_display_range() -> None:
    observation = torch.tensor([-1.0, 0.0, 1.0])

    image = _image_array(
        observation,
        (3, 1, 1),
        signed_rgb=True,
    )

    np.testing.assert_allclose(
        image,
        np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32),
    )


def test_rgb_reconstructions_prior_samples_and_spatial_maps(
    tmp_path,
) -> None:
    torch.manual_seed(123)
    model = _rgb_spatial_pixelcnn_model()

    pixels = torch.randint(0, 256, (2, 3, 32, 32), dtype=torch.int64)
    observations = pixels.to(torch.float32) / 127.5 - 1.0
    loader = [(observations, torch.tensor([1, 2]))]

    reconstruction_path = plot_reconstructions(
        model,
        loader,
        tmp_path / "rgb_reconstructions.png",
        num_images=2,
        seed=17,
        device="cpu",
        image_shape=(3, 32, 32),
        checkpoint_label="RGB test",
    )
    prior_path = plot_generations(
        model,
        tmp_path / "rgb_prior_generations.png",
        num_images=1,
        columns=1,
        seed=18,
        device="cpu",
        image_shape=(3, 32, 32),
        checkpoint_label="RGB test",
    )
    spatial_path = plot_spatial_prior_map_generations(
        model,
        tmp_path / "rgb_spatial_prior_maps.png",
        num_images=1,
        columns=1,
        seed=19,
        device="cpu",
        image_shape=(3, 32, 32),
        checkpoint_label="RGB test",
    )

    for path in (reconstruction_path, prior_path, spatial_path):
        assert path.is_file()
        assert path.stat().st_size > 0

    assert model.training is True


def test_rgb_generation_comparison_supports_factorized_spatial_prior(
    tmp_path,
) -> None:
    model = _rgb_spatial_pixelcnn_model(categorical_prior="learned")

    path = plot_generation_comparison(
        model,
        tmp_path / "rgb_generation_comparison.png",
        num_images=2,
        columns=2,
        seed=29,
        standard_deviation_scale=0.5,
        device="cpu",
        image_shape=(3, 32, 32),
    )

    assert path.is_file()
    assert path.stat().st_size > 0
    assert model.training is True


def test_rgb_component_mean_visualizations_create_figures(tmp_path) -> None:
    model = _rgb_spatial_pixelcnn_model()

    component_means_path = plot_component_mean_decodings(
        model,
        tmp_path / "rgb_component_mean_samples.png",
        columns=8,
        device="cpu",
        image_shape=(3, 32, 32),
    )
    spatial_means_path = plot_spatial_component_mean_decodings(
        model,
        tmp_path / "rgb_spatial_component_mean_samples.png",
        num_maps=1,
        columns=1,
        seed=31,
        device="cpu",
        image_shape=(3, 32, 32),
    )

    for path in (component_means_path, spatial_means_path):
        assert path.is_file()
        assert path.stat().st_size > 0

    assert model.training is True
