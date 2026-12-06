import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives.recognition import (
    categorical_prior_kl,
    conditional_codebook_kl,
    soft_commitment_mse,
    standard_normal_kl,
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


@pytest.fixture
def observations():
    torch.manual_seed(456)
    return torch.randint(0, 2, (5, 12)).float()


def test_conditional_codebook_kl_matches_manual_calculation(
    model,
    observations,
):
    logits, posterior_means, posterior_variances = (
        model.recognition(observations)
    )

    probabilities = torch.softmax(logits, dim=-1)

    codebook_means = model.generative.codebook.means.detach()
    codebook_variances = (
        model.generative.codebook.variances.detach()
    )

    mean_difference = (
        posterior_means - codebook_means.unsqueeze(0)
    )

    mean_kl = 0.5 * (
        mean_difference.square()
        / codebook_variances.unsqueeze(0)
    ).sum(dim=-1)

    variance_kl = 0.5 * (
        codebook_variances.unsqueeze(0).log()
        - posterior_variances.log()
        + posterior_variances / codebook_variances.unsqueeze(0)
        - 1.0
    ).clamp_min(0.0).sum(dim=-1)

    expected = (
        probabilities * (mean_kl + variance_kl)
    ).sum(dim=-1).mean()

    actual = conditional_codebook_kl(model, observations)

    torch.testing.assert_close(actual, expected)


def test_conditional_codebook_kl_is_nonnegative(
    model,
    observations,
):
    loss = conditional_codebook_kl(model, observations)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_conditional_codebook_kl_only_updates_recognition(
    model,
    observations,
):
    model.zero_grad(set_to_none=True)

    loss = conditional_codebook_kl(model, observations)
    loss.backward()

    recognition_parameters = list(model.recognition.parameters())
    generative_parameters = list(model.generative.parameters())

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in recognition_parameters
    )

    assert all(
        parameter.grad is None
        for parameter in generative_parameters
    )


@pytest.mark.parametrize(
    "observations",
    [
        torch.zeros(12),
        torch.zeros(2, 3, 4),
    ],
)
def test_conditional_codebook_kl_rejects_invalid_observation_shape(
    model,
    observations,
):
    with pytest.raises(ValueError, match="shape"):
        conditional_codebook_kl(model, observations)


def test_conditional_codebook_kl_rejects_empty_batch(model):
    observations = torch.empty(0, 12)

    with pytest.raises(ValueError, match="must not be empty"):
        conditional_codebook_kl(model, observations)


def test_soft_commitment_mse_matches_manual_calculation(
    model,
    observations,
):
    logits, posterior_means, _ = model.recognition(observations)

    probabilities = torch.softmax(logits, dim=-1)

    codebook_means = model.generative.codebook.means.detach()

    difference = posterior_means - codebook_means.unsqueeze(0)

    commitment_per_component = difference.square().mean(dim=-1)

    expected = (
        probabilities * commitment_per_component
    ).sum(dim=-1).mean()

    actual = soft_commitment_mse(model, observations)

    torch.testing.assert_close(actual, expected)


def test_soft_commitment_mse_is_nonnegative(
    model,
    observations,
):
    loss = soft_commitment_mse(model, observations)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_soft_commitment_mse_only_updates_recognition(
    model,
    observations,
):
    model.zero_grad(set_to_none=True)

    loss = soft_commitment_mse(model, observations)
    loss.backward()

    recognition_parameters = list(model.recognition.parameters())
    generative_parameters = list(model.generative.parameters())

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in recognition_parameters
    )

    assert all(
        parameter.grad is None
        for parameter in generative_parameters
    )


@pytest.mark.parametrize(
    "observations",
    [
        torch.zeros(12),
        torch.zeros(2, 3, 4),
    ],
)
def test_soft_commitment_mse_rejects_invalid_observation_shape(
    model,
    observations,
):
    with pytest.raises(ValueError, match="shape"):
        soft_commitment_mse(model, observations)


def test_soft_commitment_mse_rejects_empty_batch(model):
    observations = torch.empty(0, 12)

    with pytest.raises(ValueError, match="must not be empty"):
        soft_commitment_mse(model, observations)

def test_categorical_prior_kl_matches_manual_calculation(
    model,
    observations,
):
    with torch.no_grad():
        model.generative.codebook.logits.copy_(
            torch.tensor([-2.0, -0.5, 0.7, 1.3])
        )

    logits, _, _ = model.recognition(observations)
    log_q = torch.log_softmax(logits, dim=-1)
    q = log_q.exp()
    log_p = model.generative.codebook.log_prior_probs.detach()

    expected = (
        q * (log_q - log_p.unsqueeze(0))
    ).sum(dim=-1).mean()

    actual = categorical_prior_kl(model, observations)

    torch.testing.assert_close(actual, expected)


def test_categorical_prior_kl_is_nonnegative(model, observations):
    loss = categorical_prior_kl(model, observations)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= -1e-7


def test_categorical_prior_kl_only_updates_recognition(
    model,
    observations,
):
    with torch.no_grad():
        model.generative.codebook.logits.copy_(
            torch.tensor([-2.0, -0.5, 0.7, 1.3])
        )

    model.zero_grad(set_to_none=True)

    loss = categorical_prior_kl(model, observations)
    loss.backward()

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.recognition.parameters()
    )

    assert all(
        parameter.grad is None
        for parameter in model.generative.parameters()
    )


@pytest.mark.parametrize(
    "observations",
    [
        torch.zeros(12),
        torch.zeros(2, 3, 4),
    ],
)
def test_categorical_prior_kl_rejects_invalid_observation_shape(
    model,
    observations,
):
    with pytest.raises(ValueError, match="shape"):
        categorical_prior_kl(model, observations)


def test_categorical_prior_kl_rejects_empty_batch(model):
    with pytest.raises(ValueError, match="must not be empty"):
        categorical_prior_kl(model, torch.empty(0, 12))

def test_standard_normal_kl_matches_manual_calculation(
    model,
    observations,
):
    logits, means, variances = model.recognition(observations)
    probabilities = torch.softmax(logits, dim=-1)

    kl_per_component = 0.5 * (
        means.square()
        + variances
        - variances.log()
        - 1.0
    ).sum(dim=-1)

    expected = (
        probabilities * kl_per_component
    ).sum(dim=-1).mean()

    actual = standard_normal_kl(model, observations)

    torch.testing.assert_close(actual, expected)


def test_standard_normal_kl_is_nonnegative(model, observations):
    loss = standard_normal_kl(model, observations)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= -1e-7


def test_standard_normal_kl_only_updates_recognition(
    model,
    observations,
):
    model.zero_grad(set_to_none=True)

    loss = standard_normal_kl(model, observations)
    loss.backward()

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.recognition.parameters()
    )

    assert all(
        parameter.grad is None
        for parameter in model.generative.parameters()
    )


@pytest.mark.parametrize(
    "observations",
    [
        torch.zeros(12),
        torch.zeros(2, 3, 4),
    ],
)
def test_standard_normal_kl_rejects_invalid_observation_shape(
    model,
    observations,
):
    with pytest.raises(ValueError, match="shape"):
        standard_normal_kl(model, observations)


def test_standard_normal_kl_rejects_empty_batch(model):
    with pytest.raises(ValueError, match="must not be empty"):
        standard_normal_kl(model, torch.empty(0, 12))