import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    sleep_objective,
    wake_objective,
    wake_objective_without_codebook,
)


@pytest.fixture
def model() -> WakeSleepModel:
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.fixture
def observations() -> torch.Tensor:
    torch.manual_seed(456)
    return torch.randint(0, 2, (5, 12)).float()


def test_wake_objective_matches_manual_calculation(model, observations):
    actual_generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)

    with torch.no_grad():
        indices, latent = model.sample_posterior(
            observations,
            generator=expected_generator,
        )

    expected = -model.log_joint(observations, latent, indices).mean()

    actual = wake_objective(
        model,
        observations,
        generator=actual_generator,
    )

    torch.testing.assert_close(actual, expected)
    assert actual.ndim == 0


def test_sleep_objective_matches_manual_calculation(model):
    actual_generator = torch.Generator().manual_seed(8)
    expected_generator = torch.Generator().manual_seed(8)

    with torch.no_grad():
        indices, latent, generated_observations = model.sample_prior(
            5,
            generator=expected_generator,
        )

    expected = -model.log_posterior(
        generated_observations,
        latent,
        indices,
    ).mean()

    actual = sleep_objective(
        model,
        batch_size=5,
        generator=actual_generator,
    )

    torch.testing.assert_close(actual, expected)
    assert actual.ndim == 0


def test_wake_objective_updates_only_generative_parameters(
    model,
    observations,
):
    model.zero_grad(set_to_none=True)

    loss = wake_objective(model, observations)
    loss.backward()

    assert all(
        parameter.grad is not None
        for parameter in model.generative_parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )


def test_sleep_objective_updates_only_recognition_parameters(model):
    model.zero_grad(set_to_none=True)

    loss = sleep_objective(model, batch_size=5)
    loss.backward()

    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )
    assert all(
        parameter.grad is not None
        for parameter in model.recognition_parameters()
    )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_sleep_objective_rejects_nonpositive_batch_size(model, batch_size):
    with pytest.raises(ValueError, match="batch_size must be positive"):
        sleep_objective(model, batch_size)


@pytest.mark.parametrize("batch_size", [1.5, "5", True])
def test_sleep_objective_rejects_noninteger_batch_size(model, batch_size):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        sleep_objective(model, batch_size)

def test_wake_objective_without_codebook_matches_manual_calculation(
    model,
    observations,
):
    actual_generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)

    with torch.no_grad():
        posterior_parameters = model.recognition(observations)

        indices, latent = model.recognition.sample_from_parameters(
            *posterior_parameters,
            generator=expected_generator,
        )

    expected = -(
        model.generative.codebook.log_prior(indices)
        + model.generative.decoder.log_prob(observations, latent)
    ).mean()

    actual = wake_objective_without_codebook(
        model,
        observations,
        generator=actual_generator,
    )

    torch.testing.assert_close(actual, expected)


def test_wake_objective_without_codebook_excludes_gaussian_gradients(
    model,
    observations,
):
    model.zero_grad(set_to_none=True)

    loss = wake_objective_without_codebook(model, observations)
    loss.backward()

    codebook = model.generative.codebook

    assert codebook.logits.grad is not None
    assert codebook.means.grad is None
    assert codebook.raw_variances.grad is None

    assert all(
        parameter.grad is not None
        for parameter in model.generative.decoder.parameters()
    )

    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )