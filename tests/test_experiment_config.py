
import pytest

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)


def test_default_experiment_settings():
    settings = ExperimentSettings()

    assert settings.seed == 42
    assert settings.batch_size == 128
    assert settings.num_components == 32
    assert settings.latent_dim == 2


def test_default_experiment_options():
    options = ExperimentOptions()

    assert options.initialization == "random"
    assert options.wake_codebook_estimator == "sampled"
    assert options.learnable_prior


def test_stage3_analytic_configuration_is_valid():
    options = ExperimentOptions(
        initialization="stage2-checkpoint",
        wake_codebook_estimator="analytic",
        mutual_information_weight=0.5,
    )

    assert options.wake_codebook_estimator == "analytic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resume": True, "restart": True},
        {"categorical_prior": "uniform", "initialization": "stage2-checkpoint",
         "mutual_information_weight": 0.5},
        {"initialization": "stage2-checkpoint", "mutual_information_weight": 0.0},
        {"wake_codebook_estimator": "analytic"},
        {"wake_codebook_estimator": "invalid"},
        {"epochs": 0},
        {"mutual_information_weight": float("nan")},
    ],
)
def test_invalid_experiment_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ExperimentOptions(**kwargs)


def test_invalid_experiment_settings():
    with pytest.raises(ValueError, match="num_components"):
        ExperimentSettings(num_components=0)

    with pytest.raises(ValueError, match="learning_rate"):
        ExperimentSettings(learning_rate=0.0)
