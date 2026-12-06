
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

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
        lambda config: make_fake_data(),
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
    assert components.experiment_config["initialization"] == "random"
    assert components.initialization_summary["method"] == "random"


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
