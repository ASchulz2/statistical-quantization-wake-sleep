from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts import generate_from_checkpoint as generation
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


def test_load_generation_model_reconstructs_checkpoint_architecture(
    tmp_path: Path,
) -> None:
    original = _small_model()
    checkpoint_path = tmp_path / "model.pt"
    experiment_config = {
        "num_components": 3,
        "latent_dim": 2,
        "observation_dim": 4,
        "decoder_hidden_dims": [8],
        "recognition_hidden_dims": [8],
        "categorical_prior": "learned",
        "recognition_activation": "tanh",
        "decoder_activation": "tanh",
        "batch_size": 4,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 12,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 12
    assert settings.num_components == 3
    assert settings.latent_dim == 2
    assert settings.decoder_hidden_dims == (8,)
    assert settings.recognition_hidden_dims == (8,)
    assert loaded.training is False

    for name, value in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_load_generation_model_requires_experiment_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "missing_metadata.pt"
    torch.save(
        {
            "completed_epochs": 1,
            "model_state_dict": {},
            "extra_state": {},
        },
        checkpoint_path,
    )

    try:
        generation.load_generation_model(
            checkpoint_path,
            torch.device("cpu"),
        )
    except ValueError as exc:
        assert "experiment_config" in str(exc)
    else:
        raise AssertionError("Expected missing experiment metadata to fail.")


def test_interactive_generation_prompts_for_additional_rounds(
    monkeypatch,
    tmp_path: Path,
) -> None:
    model = _small_model()
    calls: list[dict[str, object]] = []

    def fake_plot_generation_comparison(
        model_arg: WakeSleepModel,
        output_path: Path,
        **kwargs: object,
    ) -> Path:
        assert model_arg is model
        calls.append({"output_path": output_path, **kwargs})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.touch()
        return output_path

    responses = iter(("not-a-number", "5", "0.5", ""))
    monkeypatch.setattr(
        generation,
        "plot_generation_comparison",
        fake_plot_generation_comparison,
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))

    generation.run_interactive_generation(
        model,
        checkpoint_label="test checkpoint",
        output_dir=tmp_path / "generated",
        initial_num_images=2,
        columns=2,
        seed=45,
        device=torch.device("cpu"),
    )

    assert len(calls) == 2
    assert calls[0]["num_images"] == 2
    assert calls[1]["num_images"] == 5
    assert calls[0]["standard_deviation_scale"] == 1.0
    assert calls[1]["standard_deviation_scale"] == 0.5
    assert calls[0]["seed"] == 45
    assert calls[1]["seed"] == 46
    assert calls[0]["image_shape"] == (1, 28, 28)
    assert calls[0]["output_path"] == (
        tmp_path / "generated" / "round_0001_n0002_std1p0.png"
    )
    assert calls[1]["output_path"] == (
        tmp_path / "generated" / "round_0002_n0005_std0p5.png"
    )


def test_load_generation_model_reconstructs_convolutional_recognition(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=784,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(16,),
        recognition_architecture="conv",
    )
    checkpoint_path = tmp_path / "conv_model.pt"
    experiment_config = {
        "num_components": 3,
        "latent_dim": 2,
        "observation_dim": 784,
        "decoder_hidden_dims": [8],
        "recognition_hidden_dims": [16],
        "recognition_architecture": "conv",
        "categorical_prior": "learned",
        "batch_size": 4,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 2,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 2
    assert settings.recognition_architecture == "conv"
    assert loaded.recognition.architecture == "conv"
    assert isinstance(loaded.recognition.encoder[0], torch.nn.Conv2d)


def test_load_generation_model_reconstructs_convolutional_decoder(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=784,
        decoder_architecture="conv",
        recognition_hidden_dims=(8,),
    )
    checkpoint_path = tmp_path / "convolutional_model.pt"
    experiment_config = {
        "num_components": 3,
        "latent_dim": 2,
        "observation_dim": 784,
        "decoder_architecture": "conv",
        "recognition_hidden_dims": [8],
        "categorical_prior": "learned",
        "batch_size": 4,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 7,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 7
    assert settings.decoder_architecture == "conv"
    assert loaded.generative.decoder.architecture == "conv"
    assert loaded.generative.decoder(torch.randn(2, 2)).shape == (2, 784)

    for name, value in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_load_generation_model_reconstructs_convolutional_encoder_and_decoder(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=784,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(16,),
        recognition_architecture="conv",
        decoder_architecture="conv",
    )
    checkpoint_path = tmp_path / "cnn_cnn_model.pt"
    experiment_config = {
        "num_components": 3,
        "latent_dim": 2,
        "observation_dim": 784,
        "decoder_hidden_dims": [8],
        "recognition_hidden_dims": [16],
        "recognition_architecture": "conv",
        "decoder_architecture": "conv",
        "categorical_prior": "learned",
        "batch_size": 4,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 8,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 8
    assert settings.recognition_architecture == "conv"
    assert settings.decoder_architecture == "conv"
    assert loaded.recognition.architecture == "conv"
    assert loaded.generative.decoder.architecture == "conv"
    assert isinstance(loaded.recognition.encoder[0], torch.nn.Conv2d)
    assert loaded.generative.decoder(torch.randn(2, 2)).shape == (2, 784)

    for name, value in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_load_generation_model_reconstructs_spatial_codebook_checkpoint(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    checkpoint_path = tmp_path / "spatial_model.pt"
    experiment_config = {
        "dataset": "MNIST",
        "num_components": 49,
        "latent_dim": 128,
        "observation_dim": 784,
        "decoder_architecture": "conv",
        "recognition_architecture": "conv",
        "codebook_structure": "spatial",
        "num_latent_positions": 49,
        "categorical_prior": "learned",
    }
    torch.save(
        {
            "completed_epochs": 2,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )
    assert epoch == 2
    assert settings.codebook_structure == "spatial"
    assert loaded.codebook_structure == "spatial"
    components, latents, observations = loaded.sample_prior(2)
    assert components.shape == (2, 49)
    assert latents.shape == (2, 49, 128)
    assert observations.shape == (2, 784)


def test_interactive_generation_uses_spatial_pixelcnn_map_visualization(
    monkeypatch,
    tmp_path: Path,
) -> None:
    model = WakeSleepModel(
        num_components=64,
        latent_dim=128,
        observation_dim=3072,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=4,
        prior_layers=1,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=2,
    )
    calls: list[dict[str, object]] = []

    def fake_plot_spatial_prior_map_generations(
        model_arg: WakeSleepModel,
        output_path: Path,
        **kwargs: object,
    ) -> Path:
        assert model_arg is model
        calls.append({"output_path": output_path, **kwargs})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.touch()
        return output_path

    monkeypatch.setattr(
        generation,
        "plot_spatial_prior_map_generations",
        fake_plot_spatial_prior_map_generations,
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "")

    generation.run_interactive_generation(
        model,
        checkpoint_label="PixelCNN checkpoint",
        output_dir=tmp_path / "generated",
        initial_num_images=2,
        columns=2,
        seed=37,
        standard_deviation_scale=0.5,
        device=torch.device("cpu"),
    )

    assert len(calls) == 1
    assert calls[0]["output_path"] == (
        tmp_path
        / "generated"
        / "round_0001_n0002_std0p5_spatial_maps.png"
    )
    assert calls[0]["num_images"] == 2
    assert calls[0]["columns"] == 2
    assert calls[0]["seed"] == 37
    assert calls[0]["standard_deviation_scale"] == 0.5
    assert calls[0]["image_shape"] == (3, 32, 32)


def test_generation_parser_requires_checkpoint_and_configures_prior_diagnostics() -> None:
    with pytest.raises(SystemExit) as error:
        generation.build_argument_parser().parse_args([])
    assert error.value.code == 2

    args = generation.build_argument_parser().parse_args(
        ["--checkpoint", "best.pt", "--prior-diagnostic-maps", "512"]
    )
    assert args.checkpoint == Path("best.pt")
    assert args.prior_diagnostic_maps == 512

def test_load_generation_model_reconstructs_pixelcnn_spatial_checkpoint(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
        recognition_activation="tanh",
        recognition_weight_init="auto",
        decoder_activation="tanh",
        decoder_weight_init="auto",
    )
    checkpoint_path = tmp_path / "pixelcnn_model.pt"
    experiment_config = {
        "num_components": 49,
        "latent_dim": 128,
        "observation_dim": 784,
        "decoder_architecture": "conv",
        "recognition_architecture": "conv",
        "codebook_structure": "spatial",
        "categorical_prior": "pixelcnn",
        "prior_hidden_channels": 8,
        "prior_layers": 2,
        "recognition_activation": "tanh",
        "recognition_weight_init": "auto",
        "decoder_activation": "tanh",
        "decoder_weight_init": "auto",
        "decoder_hidden_dims": [256, 512],
        "recognition_hidden_dims": [512, 256],
        "batch_size": 2,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 3,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 3
    assert settings.codebook_structure == "spatial"
    assert settings.prior_hidden_channels == 8
    assert settings.prior_layers == 2
    assert settings.recognition_activation == "tanh"
    assert settings.recognition_weight_init == "auto"
    assert settings.decoder_activation == "tanh"
    assert settings.decoder_weight_init == "auto"
    assert loaded.categorical_prior == "pixelcnn"
    assert loaded.generative.spatial_prior is not None
    for name, value in original.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)


def test_load_generation_model_reconstructs_native_cifar10_rgb_checkpoint(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=64,
        latent_dim=128,
        observation_dim=3072,
        decoder_hidden_dims=(16,),
        recognition_hidden_dims=(16,),
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=4,
        prior_layers=1,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=3,
        recognition_conv_layers=4,
        decoder_conv_layers=3,
    )
    checkpoint_path = tmp_path / "cifar10_rgb_model.pt"
    experiment_config = {
        "dataset": "CIFAR10",
        "num_components": 64,
        "latent_dim": 128,
        "observation_dim": 3072,
        "decoder_hidden_dims": [16],
        "recognition_hidden_dims": [16],
        "recognition_architecture": "conv",
        "decoder_architecture": "conv",
        "codebook_structure": "spatial",
        "num_latent_positions": 64,
        "categorical_prior": "pixelcnn",
        "prior_hidden_channels": 4,
        "prior_layers": 1,
        "image_shape": [3, 32, 32],
        "observation_model": "discretized_logistic",
        "decoder_num_mixtures": 3,
        "recognition_conv_layers": 4,
        "decoder_conv_layers": 3,
        "batch_size": 2,
        "seed": 42,
    }
    torch.save(
        {
            "completed_epochs": 1,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )

    assert epoch == 1
    assert settings.dataset == "CIFAR10"
    assert settings.image_shape == (3, 32, 32)
    assert settings.observation_model == "discretized_logistic"
    assert settings.decoder_num_mixtures == 3
    assert settings.recognition_conv_layers == 4
    assert settings.decoder_conv_layers == 3
    assert loaded.observation_model == "discretized_logistic"
    assert loaded.recognition.conv_layers == 4
    assert loaded.generative.decoder.num_mixtures == 3
    assert loaded.generative.decoder.conv_layers == 3

    component_maps, latent_vectors, observations = loaded.sample_prior(1)
    assert component_maps.shape == (1, 64)
    assert latent_vectors.shape == (1, 64, 128)
    assert observations.shape == (1, 3072)
    assert torch.isfinite(observations).all()
    assert observations.min().item() >= -1.0
    assert observations.max().item() <= 1.0


def test_load_generation_model_reconstructs_independent_rgb_grid_geometry(
    tmp_path: Path,
) -> None:
    original = WakeSleepModel(
        num_components=7,
        latent_dim=40,
        observation_dim=3072,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=4,
        prior_layers=1,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=2,
        spatial_grid_size=5,
        recognition_conv_channels=(16, 24, 32, 40),
        decoder_conv_channels=(40, 32, 24, 16),
        recognition_convs_per_scale=2,
        recognition_conv_kernel_size=5,
        recognition_downsampling_mode="max_pool",
        decoder_convs_per_scale=2,
        decoder_conv_kernel_size=5,
        decoder_upsampling_mode="bilinear",
    )
    checkpoint_path = tmp_path / "independent_grid_model.pt"
    experiment_config = {
        "dataset": "CIFAR10",
        "num_components": 7,
        "latent_dim": 40,
        "observation_dim": 3072,
        "decoder_architecture": "conv",
        "recognition_architecture": "conv",
        "codebook_structure": "spatial",
        "spatial_grid_size": 5,
        "spatial_grid_shape": [5, 5],
        "num_latent_positions": 25,
        "categorical_prior": "pixelcnn",
        "prior_hidden_channels": 4,
        "prior_layers": 1,
        "observation_model": "discretized_logistic",
        "decoder_num_mixtures": 2,
        "recognition_conv_channels": [16, 24, 32, 40],
        "decoder_conv_channels": [40, 32, 24, 16],
        "recognition_convs_per_scale": 2,
        "recognition_conv_kernel_size": 5,
        "recognition_downsampling_mode": "max_pool",
        "decoder_convs_per_scale": 2,
        "decoder_conv_kernel_size": 5,
        "decoder_upsampling_mode": "bilinear",
        "spatial_downsampling_stages": 3,
        "spatial_pyramid_shapes": [[32, 32], [16, 16], [8, 8], [5, 5]],
        "convolutional_block_type": "plain_non_residual_multiscale",
    }
    torch.save(
        {
            "completed_epochs": 1,
            "model_state_dict": original.state_dict(),
            "extra_state": {"experiment_config": experiment_config},
        },
        checkpoint_path,
    )

    loaded, epoch, settings = generation.load_generation_model(
        checkpoint_path,
        torch.device("cpu"),
    )
    components, latents, observations = loaded.sample_prior(
        2,
        generator=torch.Generator().manual_seed(71),
    )

    assert epoch == 1
    assert settings.num_components == 7
    assert settings.spatial_grid_size == 5
    assert loaded.num_components == 7
    assert loaded.num_latent_positions == 25
    assert loaded.spatial_grid_shape == (5, 5)
    assert settings.recognition_conv_channels == (16, 24, 32, 40)
    assert settings.decoder_conv_channels == (40, 32, 24, 16)
    assert settings.recognition_convs_per_scale == 2
    assert settings.recognition_conv_kernel_size == 5
    assert settings.recognition_downsampling_mode == "max_pool"
    assert settings.decoder_convs_per_scale == 2
    assert settings.decoder_conv_kernel_size == 5
    assert settings.decoder_upsampling_mode == "bilinear"
    assert loaded.recognition.encoder.scale_shapes == (
        (32, 32), (16, 16), (8, 8), (5, 5)
    )
    assert loaded.generative.decoder.spatial_pyramid.scale_shapes == (
        (32, 32), (16, 16), (8, 8), (5, 5)
    )
    for name, value in original.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)
    assert components.shape == (2, 25)
    assert latents.shape == (2, 25, 40)
    assert observations.shape == (2, 3072)
    assert torch.isfinite(observations).all()
