
import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    sleep_objective,
    sleep_objective_terms,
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


def test_sleep_objective_terms_match_manual_calculation(model):
    actual_generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)

    with torch.no_grad():
        indices, latent, observations = model.sample_prior(
            5,
            generator=expected_generator,
        )

    log_component, log_latent = model.log_posterior_terms(
        observations,
        latent,
        indices,
    )

    actual = sleep_objective_terms(
        model,
        batch_size=5,
        generator=actual_generator,
    )

    torch.testing.assert_close(
        actual.categorical_posterior_nll,
        -log_component.mean(),
    )
    torch.testing.assert_close(
        actual.conditional_gaussian_posterior_nll,
        -log_latent.mean(),
    )
    torch.testing.assert_close(
        actual.total,
        -log_component.mean() - log_latent.mean(),
    )


def test_sleep_objective_preserves_scalar_interface(model):
    terms_generator = torch.Generator().manual_seed(8)
    legacy_generator = torch.Generator().manual_seed(8)

    terms = sleep_objective_terms(
        model,
        batch_size=5,
        generator=terms_generator,
    )

    legacy_loss = sleep_objective(
        model,
        batch_size=5,
        generator=legacy_generator,
    )

    torch.testing.assert_close(legacy_loss, terms.total)
    assert legacy_loss.ndim == 0


def test_categorical_sleep_term_updates_only_categorical_recognition_head(
    model,
):
    model.zero_grad(set_to_none=True)

    terms = sleep_objective_terms(model, batch_size=5)
    terms.categorical_posterior_nll.backward()

    assert model.recognition.component_head.weight.grad is not None
    assert model.recognition.encoder[0].weight.grad is not None

    assert model.recognition.mean_head.weight.grad is None
    assert model.recognition.raw_variance_head.weight.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )


def test_conditional_gaussian_sleep_term_updates_gaussian_heads(model):
    model.zero_grad(set_to_none=True)

    terms = sleep_objective_terms(model, batch_size=5)
    terms.conditional_gaussian_posterior_nll.backward()

    assert model.recognition.mean_head.weight.grad is not None
    assert model.recognition.raw_variance_head.weight.grad is not None
    assert model.recognition.encoder[0].weight.grad is not None

    assert model.recognition.component_head.weight.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_sleep_objective_terms_reject_nonpositive_batch_size(
    model,
    batch_size,
):
    with pytest.raises(ValueError, match="batch_size must be positive"):
        sleep_objective_terms(model, batch_size)


@pytest.mark.parametrize("batch_size", [1.5, "5", True])
def test_sleep_objective_terms_reject_noninteger_batch_size(
    model,
    batch_size,
):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        sleep_objective_terms(model, batch_size)
