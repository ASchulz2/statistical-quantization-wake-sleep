
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import statistical_wake_sleep.experiment.factory as factory
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)


def make_settings() -> ExperimentSettings:
    return ExperimentSettings(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


def make_fake_data():
    return SimpleNamespace(
        pixel_means=torch.full((12,), 0.3),
        train=[],
        validation=[],
        test=[],
    )


def install_fake_data(monkeypatch) -> None:
    monkeypatch.setattr(
        factory,
        "create_mnist_dataloaders",
        lambda config, *, train_augmentation=None: make_fake_data()
    )
    monkeypatch.setattr(factory, "seed_everything", lambda seed: None)


def make_stage2_checkpoint(
    path: Path,
    settings: ExperimentSettings,
) -> WakeSleepModel:
    torch.manual_seed(123)

    source_model = WakeSleepModel(
        num_components=settings.num_components,
        latent_dim=settings.latent_dim,
        observation_dim=settings.observation_dim,
        decoder_hidden_dims=settings.decoder_hidden_dims,
        recognition_hidden_dims=settings.recognition_hidden_dims,
        learnable_prior=True,
    )

    config = {
        "dataset": "MNIST",
        "seed": settings.seed,
        "num_components": settings.num_components,
        "latent_dim": settings.latent_dim,
        "observation_dim": settings.observation_dim,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": "posterior-codebook",
    }

    torch.save(
        {
            "completed_epochs": 19,
            "model_state_dict": source_model.state_dict(),
            "extra_state": {
                "experiment_config": config,
                "best_mutual_information_epoch": 19,
                "best_validation_mutual_information": 3.381625,
            },
        },
        path,
    )

    return source_model


def test_factory_creates_default_experiment(monkeypatch):
    install_fake_data(monkeypatch)

    components = factory.create_experiment_components(
        ExperimentOptions(),
        make_settings(),
    )

    assert components.model.num_components == 4
    assert components.model.latent_dim == 2
    assert components.trainer.config.wake_codebook_estimator == "sampled"
    assert components.experiment_config["dataset"] == "MNIST"
    assert components.experiment_config["decoder_architecture"] == "mlp"
    assert components.experiment_config["initialization"] == "random"
    assert components.initialization_summary["method"] == "random"


def test_factory_forwards_fashion_mnist_dataset(monkeypatch):
    captured = {}

    def fake_loader(config, *, train_augmentation=None):
        captured["dataset"] = config.dataset
        return make_fake_data()

    monkeypatch.setattr(factory, "create_mnist_dataloaders", fake_loader)
    monkeypatch.setattr(factory, "seed_everything", lambda seed: None)

    settings = ExperimentSettings(
        dataset="FashionMNIST",
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )
    components = factory.create_experiment_components(
        ExperimentOptions(),
        settings,
    )

    assert captured["dataset"] == "FashionMNIST"
    assert components.experiment_config["dataset"] == "FashionMNIST"


def test_factory_allows_analytic_estimator_with_random_initialization(monkeypatch):
    install_fake_data(monkeypatch)

    components = factory.create_experiment_components(
        ExperimentOptions(
            initialization="random",
            wake_codebook_estimator="analytic",
        ),
        make_settings(),
    )

    assert components.trainer.config.wake_codebook_estimator == "analytic"
    assert components.trainer.config.codebook_update == "gradient"
    assert components.experiment_config["initialization"] == "random"
    assert components.experiment_config["wake_codebook_estimator"] == "analytic"


def test_factory_wires_online_moments_and_analytic_wake_together(monkeypatch):
    install_fake_data(monkeypatch)

    components = factory.create_experiment_components(
        ExperimentOptions(
            initialization="random",
            wake_codebook_estimator="analytic",
            codebook_update="online-moments",
            online_moments_decay=0.95,
            online_moments_min_effective_mass=2.0,
            online_moments_variance_epsilon=1e-5,
        ),
        make_settings(),
    )

    config = components.trainer.config
    assert config.wake_codebook_estimator == "analytic"
    assert config.codebook_update == "online-moments"
    assert config.online_moments_decay == 0.95
    assert config.online_moments_min_effective_mass == 2.0
    assert config.online_moments_variance_epsilon == 1e-5


def test_factory_applies_stage1_initialization(monkeypatch):
    install_fake_data(monkeypatch)

    components = factory.create_experiment_components(
        ExperimentOptions(initialization="stage1"),
        make_settings(),
    )

    summary = components.initialization_summary

    assert summary["method"] == "stage1"
    assert summary["pixel_mean_min"] == pytest.approx(0.3)
    assert summary["pixel_mean_max"] == pytest.approx(0.3)


def test_factory_loads_stage2_weights_and_creates_fresh_optimizers(
    monkeypatch,
    tmp_path,
):
    install_fake_data(monkeypatch)
    settings = make_settings()

    checkpoint_path = tmp_path / "stage2_best_mi.pt"
    source_model = make_stage2_checkpoint(checkpoint_path, settings)

    options = ExperimentOptions(
        initialization="stage2-checkpoint",
        mutual_information_weight=0.5,
        wake_codebook_estimator="analytic",
        stage2_checkpoint=checkpoint_path,
    )

    components = factory.create_experiment_components(options, settings)

    for name, parameter in components.model.state_dict().items():
        torch.testing.assert_close(
            parameter.detach().cpu(),
            source_model.state_dict()[name].detach().cpu(),
        )

    assert components.trainer.config.wake_codebook_estimator == "analytic"
    assert components.trainer.generative_optimizer.state == {}
    assert components.trainer.recognition_optimizer.state == {}

    assert components.initialization_summary["completed_epochs"] == 19
    assert (
        components.initialization_summary["best_mutual_information_epoch"]
        == 19
    )
    assert (
        components.experiment_config["stage2_checkpoint"]
        == str(checkpoint_path)
    )


def test_factory_resume_skips_external_stage2_initialization(
    monkeypatch,
    tmp_path,
):
    install_fake_data(monkeypatch)

    def unexpected_checkpoint_load(*args, **kwargs):
        raise AssertionError("Stage 2 initialization must be skipped on resume.")

    monkeypatch.setattr(
        factory,
        "load_stage2_checkpoint",
        unexpected_checkpoint_load,
    )

    options = ExperimentOptions(
        initialization="stage2-checkpoint",
        mutual_information_weight=0.5,
        resume=True,
        stage2_checkpoint=tmp_path / "does_not_exist.pt",
    )

    components = factory.create_experiment_components(
        options,
        make_settings(),
    )

    assert components.initialization_summary["restored_from"] == "latest.pt"

def test_factory_wires_objective_config(monkeypatch):
    install_fake_data(monkeypatch)

    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=2.0,
            categorical_prior_nll=0.5,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.25,
            conditional_gaussian_posterior_nll=3.0,
        ),
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.4,
        ),
    )

    options = ExperimentOptions(
        objective_config=objective_config,
        initialization="random",
    )

    components = factory.create_experiment_components(
        options,
        make_settings(),
    )

    assert components.trainer.config.objective_config == objective_config

    assert components.experiment_config["objective_config"] == {
        "wake": {
            "decoder_nll": 2.0,
            "categorical_prior_nll": 0.5,
            "codebook_nll": 0.0,
        },
        "sleep": {
            "categorical_posterior_nll": 0.25,
            "conditional_gaussian_posterior_nll": 3.0,
            "moment_matching": 0.0,
            "moment_matching_variance_weight": 1.0,
        },
        "recognition": {
            "mutual_information_reward": 0.4,
            "categorical_prior_kl": 0.0,
            "conditional_codebook_kl": 0.0,
            "commitment_mse": 0.0,
            "standard_normal_kl": 0.0,
        },
        "generative_regularizers": {
            "categorical_prior_uniform_kl": 0.0,
            "codebook_standard_normal_kl": 0.0,
        },
    }

def test_factory_forwards_network_settings_and_records_metadata(monkeypatch):
    install_fake_data(monkeypatch)

    settings = ExperimentSettings(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8, 6),
        recognition_hidden_dims=(8, 6),
        recognition_activation="leaky_relu",
        recognition_negative_slope=0.2,
        recognition_weight_init="kaiming_normal",
        recognition_bias_init="zeros",
        recognition_head_weight_init="xavier_uniform",
        recognition_head_bias_init="constant",
        recognition_head_bias_value=0.15,
        decoder_activation="gelu",
        decoder_weight_init="xavier_normal",
        decoder_bias_init="zeros",
        decoder_output_weight_init="orthogonal",
        decoder_output_bias_init="constant",
        decoder_output_bias_value=0.15,
    )

    components = factory.create_experiment_components(
        ExperimentOptions(initialization="random"),
        settings,
    )

    recognition = components.model.recognition
    decoder = components.model.generative.decoder

    assert isinstance(recognition.encoder[1], nn.LeakyReLU)
    assert recognition.encoder[1].negative_slope == 0.2
    assert isinstance(decoder.network[1], nn.GELU)

    for layer in (recognition.encoder[0], recognition.encoder[2]):
        torch.testing.assert_close(
            layer.bias,
            torch.zeros_like(layer.bias),
        )

    for layer in (recognition.component_head, recognition.mean_head):
        torch.testing.assert_close(
            layer.bias,
            torch.full_like(layer.bias, 0.15),
        )

    for layer in (decoder.network[0], decoder.network[2]):
        torch.testing.assert_close(
            layer.bias,
            torch.zeros_like(layer.bias),
        )

    torch.testing.assert_close(
        decoder.network[-1].bias,
        torch.full_like(decoder.network[-1].bias, 0.15),
    )

    metadata = components.experiment_config

    assert metadata["recognition_activation"] == "leaky_relu"
    assert metadata["recognition_conv_layers"] == settings.recognition_conv_layers
    assert metadata["decoder_conv_layers"] == settings.decoder_conv_layers
    assert metadata["recognition_weight_init"] == "kaiming_normal"
    assert metadata["recognition_head_bias_value"] == 0.15
    assert metadata["decoder_activation"] == "gelu"
    assert metadata["decoder_weight_init"] == "xavier_normal"
    assert metadata["decoder_output_weight_init"] == "orthogonal"
    assert metadata["decoder_output_bias_value"] == 0.15


def test_factory_derives_spatial_pyramid_depth_from_latent_grid():
    settings = ExperimentSettings(
        dataset="CIFAR10",
        spatial_grid_size=4,
        prior_hidden_channels=4,
        prior_layers=1,
    )
    model = factory._create_model(
        settings,
        ExperimentOptions(categorical_prior="pixelcnn"),
    )

    assert model.recognition.encoder.num_downsampling_stages == 3
    assert len(model.recognition.encoder.stages) == 4
    assert model.generative.decoder.spatial_pyramid.num_upsampling_stages == 3
    assert len(model.generative.decoder.spatial_pyramid.upsampling_blocks) == 3
    assert model.recognition.conv_channels == (32, 64, 128, 128)
    assert model.generative.decoder.conv_channels == (128, 128, 64, 32)


def test_factory_wires_convolutional_recognition_architecture(monkeypatch):
    install_fake_data(monkeypatch)
    settings = ExperimentSettings(
        observation_dim=784,
        recognition_hidden_dims=(16,),
        recognition_architecture="conv",
    )

    components = factory.create_experiment_components(
        ExperimentOptions(),
        settings,
    )

    assert components.model.recognition.architecture == "conv"
    assert components.experiment_config["recognition_architecture"] == "conv"


def test_factory_forwards_and_records_convolutional_decoder(monkeypatch):
    install_fake_data(monkeypatch)
    settings = ExperimentSettings(
        num_components=4,
        latent_dim=2,
        observation_dim=784,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
        decoder_architecture="conv",
    )

    components = factory.create_experiment_components(
        ExperimentOptions(initialization="random"),
        settings,
    )

    decoder = components.model.generative.decoder
    assert decoder.architecture == "conv"
    assert components.experiment_config["decoder_architecture"] == "conv"
    device = next(decoder.parameters()).device
    assert decoder(torch.randn(3, 2, device=device)).shape == (3, 784)


def test_factory_applies_stage1_pixel_bias_for_convolutional_decoder(
    monkeypatch,
):
    monkeypatch.setattr(
        factory,
        "create_mnist_dataloaders",
        lambda config, *, train_augmentation=None: SimpleNamespace(
            pixel_means=torch.full((784,), 0.3),
            train=[],
            validation=[],
            test=[],
        ),
    )
    monkeypatch.setattr(factory, "seed_everything", lambda seed: None)
    settings = ExperimentSettings(
        num_components=4,
        latent_dim=2,
        observation_dim=784,
        decoder_architecture="conv",
        recognition_hidden_dims=(8,),
    )

    components = factory.create_experiment_components(
        ExperimentOptions(initialization="stage1"),
        settings,
    )

    expected_bias = torch.logit(torch.tensor(0.3))
    assert components.initialization_summary["method"] == "stage1"
    assert components.initialization_summary[
        "mean_decoder_output_bias"
    ] == pytest.approx(expected_bias.item())
    output_bias = components.model.generative.decoder.output_bias
    torch.testing.assert_close(
        output_bias,
        torch.full_like(output_bias, expected_bias.item()),
    )


def test_factory_wires_native_cifar10_rgb_pipeline(monkeypatch):
    captured = {}

    fake_data = SimpleNamespace(
        pixel_means=torch.full((3072,), 0.4),
        train=[],
        validation=[],
        test=[],
        codebook_initialization=[],
    )

    def fake_cifar10_loader(config, *, train_augmentation=None):
        captured["config"] = config
        captured["train_augmentation"] = train_augmentation
        return fake_data

    monkeypatch.setattr(
        factory,
        "create_cifar10_dataloaders",
        fake_cifar10_loader,
    )
    monkeypatch.setattr(factory, "seed_everything", lambda seed: None)

    settings = ExperimentSettings(
        dataset="CIFAR10",
        num_components=7,
        spatial_grid_size=4,
        observation_dim=3072,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        decoder_num_mixtures=7,
        batch_size=16,
        data_dir=Path("cifar-data"),
        download=False,
    )
    options = ExperimentOptions(
        categorical_prior="pixelcnn",
        initialization="random",
        mutual_information_weight=0.5,
    )

    components = factory.create_experiment_components(options, settings)

    assert captured["config"].data_dir == settings.data_dir
    assert captured["config"].batch_size == settings.batch_size
    assert captured["config"].seed == settings.seed
    assert captured["config"].download is False
    assert captured["train_augmentation"] is None

    assert components.model.image_shape == (3, 32, 32)
    assert components.model.observation_dim == 3072
    assert components.model.num_components == 7
    assert components.model.num_latent_positions == 16
    assert components.model.spatial_grid_shape == (4, 4)
    assert components.model.observation_model == "discretized_logistic"
    assert components.model.decoder_num_mixtures == 7
    assert components.model.generative.spatial_prior is not None

    decoder = components.model.generative.decoder
    assert decoder.image_shape == (3, 32, 32)
    assert decoder.num_mixtures == 7

    # The factory places the model on the trainer's selected device. Match
    # every direct decoder input to that device (CUDA when available).
    device = next(decoder.parameters()).device
    latents = torch.randn(2, 16, 2, device=device)
    assert decoder(latents).shape == (2, 70, 32, 32)

    observations = torch.rand(2, 3072, device=device) * 2.0 - 1.0
    log_probability = decoder.log_prob(observations, latents)
    assert log_probability.shape == (2,)
    assert torch.isfinite(log_probability).all()

    metadata = components.experiment_config
    assert metadata["dataset"] == "CIFAR10"
    assert metadata["image_shape"] == [3, 32, 32]
    assert metadata["num_components"] == 7
    assert metadata["num_latent_positions"] == 16
    assert metadata["spatial_grid_size"] == 4
    assert metadata["spatial_grid_shape"] == [4, 4]
    assert metadata["spatial_downsampling_stages"] == 3
    assert metadata["spatial_pyramid_shapes"] == [
        [32, 32],
        [16, 16],
        [8, 8],
        [4, 4],
    ]
    assert metadata["convolutional_block_type"] == "plain_non_residual_multiscale"
    assert metadata["observation_model"] == "discretized_logistic"
    assert metadata["decoder_num_mixtures"] == 7
    assert metadata["channel_order"] == "RGB"
    assert metadata["input_range"] == [-1.0, 1.0]
    assert metadata["input_quantization_levels"] == 256
    assert metadata["pixel_mean_initialization_range"] == [0.0, 1.0]


def test_factory_forwards_custom_spatial_pyramid_channel_schedules():
    settings = ExperimentSettings(
        dataset="CIFAR10",
        num_components=8,
        spatial_grid_size=4,
        recognition_conv_channels=(48, 64, 96, 128),
        decoder_conv_channels=(128, 96, 64, 48),
        decoder_num_mixtures=1,
        prior_hidden_channels=8,
        prior_layers=1,
    )
    model = factory._create_model(
        settings,
        ExperimentOptions(categorical_prior="pixelcnn"),
    )
    recognition_convolutions = [
        layer
        for layer in model.recognition.encoder.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    assert [
        (layer.in_channels, layer.out_channels)
        for layer in recognition_convolutions
    ] == [(3, 48), (48, 64), (64, 96), (96, 128)]
    assert model.recognition.component_head.in_channels == 128

    decoder = model.generative.decoder
    assert decoder.spatial_pyramid.projection.out_channels == 128
    decoder_convolutions = [
        layer
        for module in (decoder.spatial_pyramid, decoder.network)
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    assert [
        (layer.in_channels, layer.out_channels)
        for layer in decoder_convolutions
    ] == [(2, 128), (128, 96), (96, 64), (64, 48), (48, 10)]
