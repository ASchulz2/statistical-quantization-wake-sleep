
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


@pytest.mark.parametrize(
    "initialization",
    ["random", "stage1", "pixel-bias", "recognition-only"],
)
def test_analytic_estimator_is_independent_of_initialization(initialization):
    options = ExperimentOptions(
        initialization=initialization,
        wake_codebook_estimator="analytic",
    )

    assert options.initialization == initialization
    assert options.wake_codebook_estimator == "analytic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resume": True, "restart": True},
        {"categorical_prior": "uniform", "initialization": "stage2-checkpoint",
         "mutual_information_weight": 0.5},
        {"initialization": "stage2-checkpoint", "mutual_information_weight": 0.0},
        {"wake_codebook_estimator": "invalid"},
        {"codebook_update": "invalid"},
        {"online_moments_decay": 1.0},
        {"online_moments_decay": -0.1},
        {"online_moments_min_effective_mass": 0.0},
        {"online_moments_variance_epsilon": 0.0},
        {"epochs": 0},
        {"mutual_information_weight": float("nan")},
    ],
)
def test_invalid_experiment_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ExperimentOptions(**kwargs)


def test_online_moments_configuration_is_valid():
    options = ExperimentOptions(
        codebook_update="online-moments",
        online_moments_decay=0.95,
        online_moments_min_effective_mass=2.0,
        online_moments_variance_epsilon=1e-5,
        wake_codebook_estimator="analytic",
        initialization="random",
    )

    assert options.codebook_update == "online-moments"
    assert options.online_moments_decay == 0.95
    assert options.wake_codebook_estimator == "analytic"


def test_invalid_experiment_settings():
    with pytest.raises(ValueError, match="num_components"):
        ExperimentSettings(num_components=0)

    with pytest.raises(ValueError, match="learning_rate"):
        ExperimentSettings(learning_rate=0.0)

def test_disabled_wake_estimator_is_valid():
    options = ExperimentOptions(
        wake_codebook_estimator="disabled",
        codebook_update="online-moments",
    )

    assert options.wake_codebook_estimator == "disabled"
    assert options.codebook_update == "online-moments"

def test_posterior_codebook_initialization_allows_zero_training_mi():
    options = ExperimentOptions(
        initialization="posterior-codebook",
        mutual_information_weight=0.0,
        wake_codebook_estimator="disabled",
        codebook_update="online-moments",
    )

    assert options.mutual_information_weight == 0.0
    assert options.initialization == "posterior-codebook"