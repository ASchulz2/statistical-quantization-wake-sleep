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

def test_stage1_initialization_updates_decoder_and_recognition(model, batch):
    pixel_means = torch.linspace(0.1, 0.9, model.observation_dim)

    model.initialize_stage1(pixel_means)

    output_layer = model.generative.decoder.network[-1]

    expected_bias = torch.logit(
        pixel_means.clamp(1e-4, 1.0 - 1e-4)
    )

    torch.testing.assert_close(output_layer.bias, expected_bias)

    # Recognition variances remain initialized to one.
    _, means, variances = model.recognition(batch)

    torch.testing.assert_close(
        variances,
        torch.ones_like(variances),
    )

    # The model remains operational after initialization.
    indices, latent = model.sample_posterior(batch)

    assert indices.shape == (batch.shape[0],)
    assert latent.shape == (batch.shape[0], model.latent_dim)


def test_stage1_initialization_does_not_change_codebook(model):
    means_before = model.generative.codebook.means.detach().clone()
    variances_before = model.generative.codebook.variances.detach().clone()

    pixel_means = torch.full((model.observation_dim,), 0.5)
    model.initialize_stage1(pixel_means)

    torch.testing.assert_close(
        model.generative.codebook.means,
        means_before,
    )
    torch.testing.assert_close(
        model.generative.codebook.variances,
        variances_before,
    )

def test_pixel_bias_initialization_preserves_all_other_parameters(model):
    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    output_bias = model.generative.decoder.network[-1].bias
    output_bias_id = id(output_bias)

    pixel_means = torch.linspace(0.1, 0.9, model.observation_dim)

    model.initialize_pixel_bias(pixel_means)

    expected_bias = torch.logit(pixel_means)

    torch.testing.assert_close(output_bias, expected_bias)

    for name, parameter in model.named_parameters():
        if id(parameter) == output_bias_id:
            continue

        assert torch.equal(parameter, original_parameters[name])

def test_recognition_only_initialization_preserves_generative_parameters(
    model,
):
    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    model.initialize_recognition_only()

    for name, parameter in model.named_parameters():
        if name.startswith("generative."):
            assert torch.equal(parameter, original_parameters[name])

        elif not name.startswith(
            (
                "recognition.component_head.",
                "recognition.mean_head.",
            )
        ):
            assert torch.equal(parameter, original_parameters[name])

    assert torch.all(model.recognition.component_head.bias == 0)
    assert torch.all(model.recognition.mean_head.bias == 0)

    assert torch.count_nonzero(
        model.recognition.component_head.weight
    ) > 0

    assert torch.count_nonzero(
        model.recognition.mean_head.weight
    ) > 0

def test_posterior_codebook_initialization_preserves_other_parameters(
    model,
):
    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }

    torch.manual_seed(123)

    responsibilities = torch.softmax(torch.randn(9, model.num_components), dim=-1)
    posterior_means = torch.randn(
        9,
        model.num_components,
        model.latent_dim,
    )
    posterior_variances = torch.rand(
        9,
        model.num_components,
        model.latent_dim,
    ) + 0.5

    masses = model.initialize_codebook_from_posterior(
        responsibilities,
        posterior_means,
        posterior_variances,
        shrinkage_strength=10.0,
    )

    torch.testing.assert_close(
        masses,
        responsibilities.sum(dim=0),
    )

    changed_parameters = {
        "generative.codebook.means",
        "generative.codebook.raw_variances",
    }

    for name, parameter in model.named_parameters():
        if name in changed_parameters:
            continue

        assert torch.equal(parameter, original_parameters[name]), name

    assert not torch.equal(
        model.generative.codebook.means,
        original_parameters["generative.codebook.means"],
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