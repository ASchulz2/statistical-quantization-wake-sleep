import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    categorical_prior_uniform_kl,
    codebook_standard_normal_kl,
)


@pytest.fixture
def model():
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


def test_categorical_prior_uniform_kl_matches_manual_calculation(model):
    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.logits.copy_(
            torch.tensor([-2.0, -0.5, 0.7, 1.3])
        )

    probabilities = codebook.prior_probs
    log_probabilities = codebook.log_prior_probs

    expected = (
        probabilities
        * (log_probabilities + torch.log(probabilities.new_tensor(4.0)))
    ).sum()

    actual = categorical_prior_uniform_kl(model)

    torch.testing.assert_close(actual, expected)


def test_categorical_prior_uniform_kl_is_zero_for_uniform_prior(model):
    loss = categorical_prior_uniform_kl(model)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-7)


def test_categorical_prior_uniform_kl_only_updates_prior_logits(model):
    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.logits.copy_(
            torch.tensor([-2.0, -0.5, 0.7, 1.3])
        )

    model.zero_grad(set_to_none=True)

    loss = categorical_prior_uniform_kl(model)
    loss.backward()

    assert codebook.logits.grad is not None
    assert torch.isfinite(codebook.logits.grad).all()
    assert codebook.logits.grad.abs().sum() > 0

    assert codebook.means.grad is None
    assert codebook.raw_variances.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative.decoder.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition.parameters()
    )


def test_categorical_prior_uniform_kl_is_zero_for_fixed_uniform_prior():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
        learnable_prior=False,
    )

    loss = categorical_prior_uniform_kl(model)

    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    assert not loss.requires_grad


def test_codebook_standard_normal_kl_matches_manual_calculation(model):
    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.means.copy_(
            torch.tensor(
                [
                    [0.2, -0.4],
                    [0.5, 0.1],
                    [-0.3, 0.7],
                    [0.0, -0.2],
                ]
            )
        )
        codebook.raw_variances.add_(0.25)

    means = codebook.means
    variances = codebook.variances

    expected = 0.5 * (
        means.square()
        + variances
        - variances.log()
        - 1.0
    ).sum(dim=-1).mean()

    actual = codebook_standard_normal_kl(model)

    torch.testing.assert_close(actual, expected)


def test_codebook_standard_normal_kl_is_nonnegative(model):
    loss = codebook_standard_normal_kl(model)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_codebook_standard_normal_kl_only_updates_codebook_moments(model):
    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.means.copy_(
            torch.tensor(
                [
                    [0.2, -0.4],
                    [0.5, 0.1],
                    [-0.3, 0.7],
                    [0.0, -0.2],
                ]
            )
        )
        codebook.raw_variances.add_(0.25)

    model.zero_grad(set_to_none=True)

    loss = codebook_standard_normal_kl(model)
    loss.backward()

    for parameter in (codebook.means, codebook.raw_variances):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0

    assert codebook.logits.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative.decoder.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition.parameters()
    )


def test_generative_regularizer_weights_default_to_zero():
    weights = GenerativeRegularizerWeights()

    assert weights.categorical_prior_uniform_kl == 0.0
    assert weights.codebook_standard_normal_kl == 0.0

    config = ObjectiveConfig()

    assert config.generative_regularizers == weights


@pytest.mark.parametrize(
    "kwargs",
    [
        {"categorical_prior_uniform_kl": -0.1},
        {"categorical_prior_uniform_kl": float("nan")},
        {"codebook_standard_normal_kl": -0.1},
        {"codebook_standard_normal_kl": float("inf")},
    ],
)
def test_generative_regularizer_weights_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        GenerativeRegularizerWeights(**kwargs)


def test_objective_config_rejects_invalid_generative_regularizer_type():
    with pytest.raises(TypeError, match="generative_regularizers"):
        ObjectiveConfig(generative_regularizers="invalid")