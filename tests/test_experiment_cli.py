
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
    assert config.options.initialization == "random"
    assert config.options.wake_codebook_estimator == "sampled"
    assert config.checkpoint_root.name == "checkpoints"
    assert config.options.objective_config.recognition.commitment_mse == 0.0
    assert (
        config.options.objective_config.generative_regularizers
        == GenerativeRegularizerWeights()
    )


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


def test_parse_arguments_accepts_stage2_configuration() -> None:
    config = cli.parse_arguments(
        [
            "--initialization",
            "posterior-codebook",
            "--mutual-information-weight",
            "0.5",
        ]
    )

    assert config.options.initialization == "posterior-codebook"
    assert config.options.mutual_information_weight == 0.5


def test_parse_arguments_accepts_analytic_estimator_with_random_initialization() -> None:
    config = cli.parse_arguments(
        [
            "--initialization",
            "random",
            "--wake-codebook-estimator",
            "analytic",
        ]
    )

    assert config.options.initialization == "random"
    assert config.options.wake_codebook_estimator == "analytic"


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


def test_parse_arguments_rejects_invalid_stage2_configuration() -> None:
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

    assert objective.recognition.mutual_information_reward == 0.4
    assert config.options.mutual_information_weight == 0.4
    assert objective.recognition.conditional_codebook_kl == 0.15
    assert objective.recognition.commitment_mse == 0.2
    assert objective.generative_regularizers.categorical_prior_uniform_kl == 0.12
    assert objective.generative_regularizers.codebook_standard_normal_kl == 0.08
