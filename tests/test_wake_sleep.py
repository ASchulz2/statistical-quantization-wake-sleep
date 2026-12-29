import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel


@pytest.fixture
def model() -> WakeSleepModel:
    torch.manual_seed(42)
    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(16, 8),
        recognition_hidden_dims=(16, 8),
    )


@pytest.fixture
def batch() -> torch.Tensor:
    torch.manual_seed(123)
    return torch.randint(0, 2, (5, 12)).float()


def test_posterior_sampling_shapes(model, batch):
    indices, latent = model.sample_posterior(batch)

    assert indices.shape == (5,)
    assert latent.shape == (5, 2)


def test_prior_sampling_shapes(model):
    indices, latent, observations = model.sample_prior(7)

    assert indices.shape == (7,)
    assert latent.shape == (7, 2)
    assert observations.shape == (7, 12)


def test_joint_log_density_is_sum_of_terms(model, batch):
    indices, latent = model.sample_posterior(batch)

    terms = model.log_joint_terms(batch, latent, indices)
    actual = model.log_joint(batch, latent, indices)

    assert len(terms) == 3
    torch.testing.assert_close(actual, sum(terms))


def test_posterior_log_density_is_sum_of_terms(model, batch):
    indices, latent = model.sample_posterior(batch)

    terms = model.log_posterior_terms(batch, latent, indices)
    actual = model.log_posterior(batch, latent, indices)

    assert len(terms) == 2
    torch.testing.assert_close(actual, sum(terms))


def test_parameter_groups_are_disjoint(model):
    generative_ids = {
        id(parameter) for parameter in model.generative_parameters()
    }
    recognition_ids = {
        id(parameter) for parameter in model.recognition_parameters()
    }
    all_ids = {
        id(parameter) for parameter in model.parameters()
    }

    assert generative_ids
    assert recognition_ids
    assert generative_ids.isdisjoint(recognition_ids)
    assert generative_ids | recognition_ids == all_ids


def test_generating_and_recognition_parameters_receive_gradients(
    model,
    batch,
):
    indices, latent = model.sample_posterior(batch)

    generative_loss = -model.log_joint(
        batch,
        latent.detach(),
        indices,
    ).mean()
    generative_loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in model.generative_parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )

    model.zero_grad(set_to_none=True)

    indices, latent = model.sample_posterior(batch)
    recognition_loss = -model.log_posterior(
        batch,
        latent,
        indices,
    ).mean()
    recognition_loss.backward()

    assert any(
        parameter.grad is not None
        for parameter in model.recognition_parameters()
    )

def test_log_posterior_terms_uses_single_recognition_forward(
    model,
    batch,
    monkeypatch,
):
    component_indices, latent_vectors = model.sample_posterior(batch)

    original_forward = model.recognition.forward
    forward_calls = 0

    def tracked_forward(observations):
        nonlocal forward_calls
        forward_calls += 1
        return original_forward(observations)

    monkeypatch.setattr(
        model.recognition,
        "forward",
        tracked_forward,
    )

    log_component, log_latent = model.log_posterior_terms(
        batch,
        latent_vectors,
        component_indices,
    )

    assert forward_calls == 1
    assert log_component.shape == (batch.shape[0],)
    assert log_latent.shape == (batch.shape[0],)