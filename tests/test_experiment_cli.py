
"""Tests for the experiment command-line interface."""

from __future__ import annotations

import statistical_wake_sleep.experiment.cli as cli
from statistical_wake_sleep.objectives import GenerativeRegularizerWeights


def test_parse_arguments_uses_experiment_defaults() -> None:
    config = cli.parse_arguments([])

    assert config.settings.dataset == "MNIST"
    assert config.settings.seed == 42
    assert config.settings.batch_size == 128
    assert config.settings.num_workers == 0
    assert config.options.epochs == 10
    assert config.options.wake_codebook_estimator == "sampled"
    assert config.options.warmup_epochs == 5
    assert config.settings.latent_dim == 2
    assert config.checkpoint_root.name == "checkpoints"
    assert config.options.objective_config.recognition.commitment_mse == 0.0
    assert config.options.objective_config.recognition.shared_latent_kl == 0.0
    assert config.options.objective_config.sleep.moment_matching == 0.0
    assert (
        config.options.objective_config.sleep.moment_matching_variance_weight
        == 1.0
    )
    assert (
        config.options.objective_config.generative_regularizers
        == GenerativeRegularizerWeights()
    )


def test_parse_arguments_accepts_fashion_mnist() -> None:
    config = cli.parse_arguments(["--dataset", "FashionMNIST"])
    assert config.settings.dataset == "FashionMNIST"


def test_parse_arguments_accepts_general_settings() -> None:
    config = cli.parse_arguments(
        [
            "--epochs",
            "25",
            "--seed",
            "123",
            "--batch-size",
            "64",
            "--data-dir",
            "datasets",
            "--checkpoint-root",
            "experiments",
            "--validation-fraction",
            "0.15",
            "--num-posterior-samples",
            "4",
            "--no-download",
            "--categorical-prior",
            "uniform",
        ]
    )

    assert config.options.epochs == 25
    assert config.settings.seed == 123
    assert config.settings.batch_size == 64
    assert config.settings.data_dir.name == "datasets"
    assert config.settings.validation_fraction == 0.15
    assert config.settings.num_posterior_samples == 4
    assert config.settings.download is False
    assert config.options.categorical_prior == "uniform"
    assert config.checkpoint_root.name == "experiments"


def test_parse_arguments_accepts_warmup_and_latent_dimension_settings() -> None:
    config = cli.parse_arguments(
        [
            "--dataset",
            "CIFAR10",
            "--num-components",
            "256",
            "--latent-dim",
            "96",
            "--recognition-conv-channels",
            "32",
            "64",
            "96",
            "--decoder-conv-channels",
            "64",
            "64",
            "32",
            "--warmup-epochs",
            "7",
            "--warmup-reconstruction-weight",
            "1.5",
            "--warmup-conditional-codebook-kl-weight",
            "0.025",
            "--warmup-commitment-mse-weight",
            "0.075",
            "--warmup-mutual-information-weight",
            "0.5",
        ]
    )

    assert config.settings.latent_dim == 96
    assert config.settings.recognition_conv_channels[-1] == 96
    assert config.settings.decoder_conv_channels[0] == 64
    assert config.options.warmup_epochs == 7
    assert config.options.warmup_reconstruction_weight == 1.5
    assert config.options.warmup_conditional_codebook_kl_weight == 0.025
    assert config.options.warmup_commitment_mse_weight == 0.075
    assert config.options.warmup_mutual_information_weight == 0.5


def test_cifar10_latent_dimension_defaults_to_recognition_bottleneck() -> None:
    config = cli.parse_arguments(["--dataset", "CIFAR10"])
    assert config.settings.latent_dim == 128


def test_removed_initialization_modes_are_not_accepted() -> None:
    import pytest

    with pytest.raises(SystemExit):
        cli.parse_arguments(["--initialization", "stage2-checkpoint"])


def test_parse_arguments_accepts_posterior_estimator() -> None:
    config = cli.parse_arguments(
        [
            "--wake-codebook-estimator",
            "posterior",
            "--codebook-update",
            "gradient",
        ]
    )

    assert config.options.wake_codebook_estimator == "posterior"
    assert config.options.codebook_update == "gradient"


def test_parse_arguments_accepts_online_moments_configuration() -> None:
    config = cli.parse_arguments(
        [
            "--codebook-update",
            "online-moments",
            "--online-moments-decay",
            "0.95",
            "--online-moments-min-effective-mass",
            "2.5",
            "--online-moments-variance-epsilon",
            "0.00001",
            "--wake-codebook-estimator",
            "analytic",
        ]
    )

    assert config.options.codebook_update == "online-moments"
    assert config.options.online_moments_decay == 0.95
    assert config.options.online_moments_min_effective_mass == 2.5
    assert config.options.online_moments_variance_epsilon == 1e-5
    assert config.options.wake_codebook_estimator == "analytic"


def test_parse_arguments_rejects_removed_initialization_argument() -> None:
    import pytest

    with pytest.raises(SystemExit):
        cli.parse_arguments(
            [
                "--initialization",
                "posterior-codebook",
                "--categorical-prior",
                "uniform",
                "--mutual-information-weight",
                "0.5",
            ]
        )


def test_parse_arguments_rejects_resume_and_restart_together() -> None:
    import pytest

    with pytest.raises(SystemExit):
        cli.parse_arguments(["--resume", "--restart"])


def test_main_runs_training_then_generates_artifacts(
    monkeypatch,
) -> None:
    expected_run = object()
    calls = []

    def fake_run_experiment(**kwargs):
        calls.append(("training", kwargs))
        return expected_run

    def fake_generate_artifacts(run):
        calls.append(("artifacts", run))

    monkeypatch.setattr(
        cli,
        "run_experiment",
        fake_run_experiment,
    )
    monkeypatch.setattr(
        cli,
        "generate_experiment_artifacts",
        fake_generate_artifacts,
    )

    result = cli.main(["--epochs", "3"])

    assert result is None
    assert len(calls) == 2
    assert calls[0][0] == "training"
    assert calls[0][1]["options"].epochs == 3
    assert calls[1] == ("artifacts", expected_run)

def test_parse_arguments_accepts_disabled_wake_estimator():
    config = cli.parse_arguments(
        [
            "--wake-codebook-estimator",
            "disabled",
            "--codebook-update",
            "online-moments",
        ]
    )

    assert config.options.wake_codebook_estimator == "disabled"
    assert config.options.codebook_update == "online-moments"

def test_parse_arguments_accepts_independent_objective_weights():
    config = cli.parse_arguments(
        [
            "--wake-decoder-nll-weight", "2.0",
            "--wake-categorical-prior-nll-weight", "0.5",
            "--wake-codebook-nll-weight", "0.0",
            "--sleep-categorical-posterior-nll-weight", "0.25",
            "--sleep-conditional-gaussian-posterior-nll-weight", "3.0",
            "--sleep-moment-matching-weight", "0.25",
            "--sleep-moment-matching-variance-weight", "1.5",
            "--mutual-information-weight", "0.4",
            "--conditional-codebook-kl-weight", "0.15",
            "--commitment-mse-weight", "0.2",
            "--categorical-prior-uniform-kl-weight", "0.12",
            "--codebook-standard-normal-kl-weight", "0.08",
        ]
    )

    objective = config.options.objective_config

    assert objective.wake.decoder_nll == 2.0
    assert objective.wake.categorical_prior_nll == 0.5
    assert objective.wake.codebook_nll == 0.0

    assert objective.sleep.categorical_posterior_nll == 0.25
    assert objective.sleep.conditional_gaussian_posterior_nll == 3.0
    assert objective.sleep.moment_matching == 0.25
    assert objective.sleep.moment_matching_variance_weight == 1.5

    assert objective.recognition.mutual_information_reward == 0.4
    assert config.options.mutual_information_weight == 0.4
    assert objective.recognition.conditional_codebook_kl == 0.15
    assert objective.recognition.commitment_mse == 0.2
    assert objective.generative_regularizers.categorical_prior_uniform_kl == 0.12
    assert objective.generative_regularizers.codebook_standard_normal_kl == 0.08

def test_parse_arguments_accepts_learning_rate() -> None:
    config = cli.parse_arguments(
        [
            "--learning-rate",
            "0.0001",
        ]
    )

    assert config.settings.learning_rate == 1e-4

def test_parse_arguments_accepts_custom_architecture() -> None:
    config = cli.parse_arguments(
        [
            "--learning-rate", "0.0001",
            "--num-components", "64",
            "--decoder-hidden-dims", "512", "256", "256",
            "--recognition-hidden-dims", "256", "256", "512",
        ]
    )

    assert config.settings.learning_rate == 1e-4
    assert config.settings.num_components == 64
    assert config.settings.decoder_hidden_dims == (512, 256, 256)
    assert config.settings.recognition_hidden_dims == (256, 256, 512)

def test_parse_arguments_accepts_network_initialization_settings():
    config = cli.parse_arguments(
        [
            "--recognition-activation", "leaky_relu",
            "--recognition-negative-slope", "0.2",
            "--recognition-weight-init", "kaiming_normal",
            "--recognition-bias-init", "zeros",
            "--recognition-head-weight-init", "xavier_uniform",
            "--recognition-head-bias-init", "constant",
            "--recognition-head-bias-value", "0.15",
            "--decoder-activation", "gelu",
            "--decoder-weight-init", "xavier_normal",
            "--decoder-bias-init", "zeros",
            "--decoder-output-weight-init", "orthogonal",
            "--decoder-output-bias-init", "constant",
            "--decoder-output-bias-value", "0.15",
        ]
    )

    settings = config.settings

    assert settings.recognition_activation == "leaky_relu"
    assert settings.recognition_negative_slope == 0.2
    assert settings.recognition_weight_init == "kaiming_normal"
    assert settings.recognition_bias_init == "zeros"
    assert settings.recognition_head_weight_init == "xavier_uniform"
    assert settings.recognition_head_bias_init == "constant"
    assert settings.recognition_head_bias_value == 0.15

    assert settings.decoder_activation == "gelu"
    assert settings.decoder_weight_init == "xavier_normal"
    assert settings.decoder_bias_init == "zeros"
    assert settings.decoder_output_weight_init == "orthogonal"
    assert settings.decoder_output_bias_init == "constant"
    assert settings.decoder_output_bias_value == 0.15


def test_parse_arguments_accepts_convolutional_recognition_architecture():
    config = cli.parse_arguments(
        ["--recognition-architecture", "conv"]
    )

    assert config.settings.recognition_architecture == "conv"


def test_parse_arguments_accepts_decoder_architecture():
    config = cli.parse_arguments(
        ["--decoder-architecture", "conv"]
    )

    assert config.settings.decoder_architecture == "conv"


def test_parse_arguments_derives_spatial_pyramid_depth_from_latent_grid():
    config = cli.parse_arguments(
        [
            "--dataset", "CIFAR10",
            "--spatial-grid-size", "4",
        ]
    )

    assert config.settings.recognition_architecture == "conv"
    assert config.settings.decoder_architecture == "conv"
    assert config.settings.recognition_conv_channels == (32, 64, 128, 128)
    assert config.settings.decoder_conv_channels == (128, 128, 64, 32)


def test_parse_arguments_accepts_spatial_codebook_configuration() -> None:
    config = cli.parse_arguments(
        [
            "--codebook-structure", "spatial",
            "--num-components", "49",
            "--recognition-architecture", "conv",
            "--decoder-architecture", "conv",
        ]
    )
    assert config.settings.codebook_structure == "spatial"
    assert config.settings.num_components == 49
    assert config.settings.recognition_architecture == "conv"
    assert config.settings.decoder_architecture == "conv"


def test_parse_arguments_accepts_spatial_pixelcnn_prior():
    config = cli.parse_arguments(
        [
            "--categorical-prior", "pixelcnn",
            "--codebook-structure", "spatial",
            "--num-components", "49",
            "--recognition-architecture", "conv",
            "--decoder-architecture", "conv",
            "--prior-hidden-channels", "24",
            "--prior-layers", "3",
            "--mutual-information-weight", "0.5",
        ]
    )

    assert config.options.categorical_prior == "pixelcnn"
    assert config.settings.prior_hidden_channels == 24
    assert config.settings.prior_layers == 3


def test_parse_arguments_rejects_pixelcnn_for_global_codebook():
    import pytest

    with pytest.raises(SystemExit):
        cli.parse_arguments(["--categorical-prior", "pixelcnn"])


def test_parse_arguments_selects_native_cifar10_rgb_configuration():
    config = cli.parse_arguments(["--dataset", "CIFAR10"])

    assert config.settings.dataset == "CIFAR10"
    assert config.settings.image_shape == (3, 32, 32)
    assert config.settings.observation_dim == 3072
    assert config.settings.num_components == 64
    assert config.settings.codebook_structure == "spatial"
    assert config.settings.spatial_grid_size == 8
    assert config.settings.recognition_architecture == "conv"
    assert config.settings.decoder_architecture == "conv"
    assert config.settings.observation_model == "discretized_logistic"
    assert config.settings.decoder_num_mixtures == 5
    assert config.options.categorical_prior == "pixelcnn"


def test_parse_arguments_accepts_custom_cifar10_logistic_mixture_count():
    config = cli.parse_arguments(
        [
            "--dataset", "CIFAR10",
            "--num-mixtures", "7",
            "--categorical-prior", "learned",
        ]
    )

    assert config.settings.decoder_num_mixtures == 7
    assert config.options.categorical_prior == "learned"


def test_parse_arguments_accepts_independent_cifar10_components_and_grid():
    config = cli.parse_arguments(
        [
            "--dataset", "CIFAR10",
            "--num-components", "49",
            "--spatial-grid-size", "4",
        ]
    )

    assert config.settings.num_components == 49
    assert config.settings.spatial_grid_size == 4
    assert config.settings.recognition_conv_channels == (32, 64, 128, 128)


def test_main_generates_rgb_artifacts_for_cifar10(
    monkeypatch,
    capsys,
):
    calls = []
    run = object()

    monkeypatch.setattr(
        cli,
        "run_experiment",
        lambda **kwargs: calls.append(("training", kwargs)) or run,
    )
    monkeypatch.setattr(
        cli,
        "generate_experiment_artifacts",
        lambda artifact_run: calls.append(("artifacts", artifact_run)),
    )

    cli.main(["--dataset", "CIFAR10"])

    assert len(calls) == 2
    assert calls[0][0] == "training"
    assert calls[0][1]["settings"].image_shape == (3, 32, 32)
    assert calls[1] == ("artifacts", run)
    assert "Experiment completed successfully." in capsys.readouterr().out


def test_cli_accepts_custom_spatial_recognition_and_decoder_channel_schedules():
    config = cli.parse_arguments([
        "--dataset", "CIFAR10",
        "--spatial-grid-size", "4",
        "--recognition-conv-channels", "48", "64", "96", "128",
        "--decoder-conv-channels", "128", "96", "64", "48",
    ])
    assert config.settings.recognition_conv_channels == (48, 64, 96, 128)
    assert config.settings.decoder_conv_channels == (128, 96, 64, 48)


def test_cli_exposes_multiscale_block_configuration():
    config = cli.parse_arguments([
        "--dataset", "CIFAR10",
        "--spatial-grid-size", "4",
        "--recognition-convs-per-scale", "2",
        "--recognition-conv-kernel-size", "5",
        "--recognition-downsampling-mode", "max_pool",
        "--decoder-convs-per-scale", "3",
        "--decoder-conv-kernel-size", "7",
        "--decoder-upsampling-mode", "bilinear",
    ])
    assert config.settings.recognition_convs_per_scale == 2
    assert config.settings.recognition_conv_kernel_size == 5
    assert config.settings.recognition_downsampling_mode == "max_pool"
    assert config.settings.decoder_convs_per_scale == 3
    assert config.settings.decoder_conv_kernel_size == 7
    assert config.settings.decoder_upsampling_mode == "bilinear"


def test_cli_accepts_non_power_of_two_spatial_grid():
    config = cli.parse_arguments([
        "--dataset", "CIFAR10",
        "--spatial-grid-size", "5",
    ])
    assert config.settings.spatial_grid_size == 5
    assert config.settings.recognition_conv_channels == (32, 64, 128, 128)
    assert config.settings.decoder_conv_channels == (128, 128, 64, 32)



def test_parse_arguments_loads_json_configuration(tmp_path, monkeypatch) -> None:
    import json

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.json"
    payload = {
        "schema_version": 1,
        "name": "shared-fashion-test",
        "settings": {
            "dataset": "FashionMNIST",
            "shared_latent": True,
            "num_components": 5,
            "recognition_conv_channels": [8, 16, 24],
            "decoder_conv_channels": [24, 16, 8],
        },
        "options": {
            "epochs": 7,
            "warmup_epochs": 2,
            "mutual_information_weight": 0.3,
        },
        "checkpoint_root": "runs/shared-fashion",
    }
    config_path.write_text(json.dumps(payload), encoding="utf-8")

    config = cli.parse_arguments(["--config", str(config_path)])

    assert config.settings.dataset == "FashionMNIST"
    assert config.settings.shared_latent is True
    assert config.settings.codebook_structure == "spatial"
    assert config.settings.recognition_architecture == "conv"
    assert config.settings.latent_dim == 24
    assert config.options.categorical_prior == "pixelcnn"
    assert config.options.epochs == 7
    assert config.options.warmup_epochs == 2
    assert config.options.mutual_information_weight == 0.3
    assert config.checkpoint_root == tmp_path / "runs" / "shared-fashion"


def test_parse_arguments_allows_resume_with_json_configuration(tmp_path, monkeypatch) -> None:
    import json

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "settings": {"dataset": "MNIST"},
                "options": {"epochs": 12},
                "checkpoint_root": "checkpoints/example",
            }
        ),
        encoding="utf-8",
    )

    config = cli.parse_arguments(["--config", str(config_path), "--resume"])

    assert config.options.resume is True
    assert config.options.restart is False
    assert config.options.epochs == 12


def test_parse_arguments_rejects_mixing_json_and_individual_options(tmp_path) -> None:
    import json

    import pytest

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "settings": {"dataset": "MNIST"},
                "options": {"epochs": 12},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit):
        cli.parse_arguments(["--config", str(config_path), "--epochs", "5"])


def test_parse_arguments_accepts_shared_latent_kl_weight() -> None:
    config = cli.parse_arguments(
        ["--shared-latent", "--shared-latent-kl-weight", "0.05"]
    )

    assert config.options.objective_config.recognition.shared_latent_kl == 0.05


def test_parse_arguments_rejects_shared_latent_kl_without_shared_latent() -> None:
    import pytest

    with pytest.raises(SystemExit):
        cli.parse_arguments(["--shared-latent-kl-weight", "0.05"])

