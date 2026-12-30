from __future__ import annotations

import pytest

from statistical_wake_sleep.experiment import cli


def test_shared_latent_flag_selects_spatial_convolutional_pixelcnn_model() -> None:
    config = cli.parse_arguments(["--shared-latent"])

    assert config.settings.shared_latent is True
    assert config.settings.codebook_structure == "spatial"
    assert config.settings.recognition_architecture == "conv"
    assert config.settings.decoder_architecture == "conv"
    assert config.settings.recognition_conv_channels[-1] == config.settings.latent_dim
    assert config.options.categorical_prior == "pixelcnn"
    assert config.settings.pixelcnn_condition_on_shared_latents is True


def test_shared_latent_supports_unconditional_pixelcnn_ablation() -> None:
    config = cli.parse_arguments(
        ["--shared-latent", "--no-pixelcnn-condition-on-shared-latents"]
    )

    assert config.settings.shared_latent is True
    assert config.settings.pixelcnn_condition_on_shared_latents is False


def test_shared_latent_rejects_non_pixelcnn_categorical_prior() -> None:
    with pytest.raises(SystemExit):
        cli.parse_arguments(
            ["--shared-latent", "--categorical-prior", "learned"]
        )


def test_shared_latent_cli_accepts_shared_latent_kl_weight() -> None:
    config = cli.parse_arguments(
        ["--shared-latent", "--shared-latent-kl-weight", "0.05"]
    )

    assert config.options.objective_config.recognition.shared_latent_kl == 0.05

