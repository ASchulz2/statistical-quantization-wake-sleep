import pytest

from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)


def test_default_objective_config_preserves_existing_loss_weights():
    config = ObjectiveConfig()

    assert config.wake.decoder_nll == 1.0
    assert config.wake.categorical_prior_nll == 1.0
    assert config.wake.codebook_nll == 1.0

    assert config.sleep.categorical_posterior_nll == 1.0
    assert config.sleep.conditional_gaussian_posterior_nll == 1.0
    assert config.sleep.moment_matching == 0.0
    assert config.sleep.moment_matching_variance_weight == 1.0

    assert config.recognition.mutual_information_reward == 0.0
    assert config.recognition.categorical_prior_kl == 0.0
    assert config.recognition.conditional_codebook_kl == 0.0
    assert config.recognition.commitment_mse == 0.0
    assert config.recognition.standard_normal_kl == 0.0
    assert config.recognition.shared_latent_kl == 0.0


def test_objective_terms_can_be_configured_independently():
    config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=1.5,
            categorical_prior_nll=0.0,
            codebook_nll=0.25,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.5,
            conditional_gaussian_posterior_nll=2.0,
            moment_matching=0.3,
            moment_matching_variance_weight=1.7,
        ),
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.5,
            categorical_prior_kl=0.1,
            conditional_codebook_kl=0.2,
            commitment_mse=0.01,
            standard_normal_kl=0.001,
            shared_latent_kl=0.05,
        ),
    )

    assert config.wake.decoder_nll == 1.5
    assert config.wake.categorical_prior_nll == 0.0
    assert config.wake.codebook_nll == 0.25

    assert config.sleep.categorical_posterior_nll == 0.5
    assert config.sleep.conditional_gaussian_posterior_nll == 2.0
    assert config.sleep.moment_matching == 0.3
    assert config.sleep.moment_matching_variance_weight == 1.7

    assert config.recognition.mutual_information_reward == 0.5
    assert config.recognition.categorical_prior_kl == 0.1
    assert config.recognition.conditional_codebook_kl == 0.2
    assert config.recognition.commitment_mse == 0.01
    assert config.recognition.standard_normal_kl == 0.001
    assert config.recognition.shared_latent_kl == 0.05


@pytest.mark.parametrize(
    ("config_type", "kwargs"),
    [
        (WakeLossWeights, {"decoder_nll": -1.0}),
        (WakeLossWeights, {"codebook_nll": float("inf")}),
        (SleepLossWeights, {"categorical_posterior_nll": float("nan")}),
        (SleepLossWeights, {"moment_matching": -0.1}),
        (SleepLossWeights, {"moment_matching_variance_weight": float("inf")}),
        (
            RecognitionObjectiveWeights,
            {"mutual_information_reward": -0.1},
        ),
        (
            RecognitionObjectiveWeights,
            {"conditional_codebook_kl": True},
        ),
        (
            RecognitionObjectiveWeights,
            {"shared_latent_kl": -0.1},
        ),
    ],
)
def test_objective_weight_groups_reject_invalid_weights(config_type, kwargs):
    with pytest.raises(ValueError):
        config_type(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wake": None},
        {"sleep": None},
        {"recognition": None},
    ],
)
def test_objective_config_rejects_invalid_groups(kwargs):
    with pytest.raises(TypeError):
        ObjectiveConfig(**kwargs)