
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


def test_spatial_sleep_objective_reconstructs_latent_grid_and_diagnostics():
    torch.manual_seed(31)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    expected_generator = torch.Generator().manual_seed(7)
    actual_generator = torch.Generator().manual_seed(7)

    with torch.no_grad():
        indices, latent, observations = model.sample_prior(
            3, generator=expected_generator
        )
    posterior_parameters = model.recognition(observations)
    log_component = model.recognition.log_prob_component(
        observations, indices, posterior_parameters=posterior_parameters
    )
    log_latent = model.recognition.log_prob_given_component(
        observations, latent, indices, posterior_parameters=posterior_parameters
    )

    terms = sleep_objective_terms(
        model, batch_size=3, generator=actual_generator
    )
    torch.testing.assert_close(
        terms.categorical_posterior_nll,
        -log_component.sum(dim=-1).mean(),
    )
    torch.testing.assert_close(
        terms.conditional_gaussian_posterior_nll,
        -log_latent.sum(dim=-1).mean(),
    )
    assert terms.diagnostics.component_indices.shape == (3 * 49,)
    assert terms.diagnostics.posterior_means.shape == (3 * 49, 128)
    assert terms.diagnostics.posterior_variances.shape == (3 * 49, 128)


def test_spatial_stratified_sleep_uses_all_codewords_and_finite_weights():
    torch.manual_seed(32)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(8),
        component_sampling="stratified",
    )
    assert terms.diagnostics.component_indices.shape == (2 * 49,)
    assert terms.diagnostics.component_coverage == 1.0
    assert torch.isfinite(terms.total)


def test_sleep_moment_matching_matches_prior_weighted_batch_moments(model):
    terms = sleep_objective_terms(
        model,
        batch_size=24,
        generator=torch.Generator().manual_seed(81),
    )
    indices = terms.diagnostics.component_indices
    posterior_means = terms.diagnostics.posterior_means
    posterior_variances = terms.diagnostics.posterior_variances
    counts = torch.bincount(indices, minlength=model.num_components)
    active = counts > 0
    safe_counts = counts.clamp_min(1).to(posterior_means.dtype)

    recovered_means = posterior_means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, posterior_means) / safe_counts.unsqueeze(-1)
    recovered_second = (
        posterior_variances + posterior_means.square()
    )
    recovered_second = posterior_means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, recovered_second) / safe_counts.unsqueeze(-1)
    recovered_variances = recovered_second - recovered_means.square()

    prior_probs = model.generative.codebook.prior_probs.detach().to(
        dtype=torch.float64
    )
    inclusion_probs = 1.0 - (1.0 - prior_probs).pow(indices.numel())
    component_weights = (prior_probs / inclusion_probs) * active
    component_weights = component_weights.to(posterior_means.dtype)

    expected_mean_mse = (
        component_weights
        * (
            recovered_means - terms.diagnostics.codebook_means
        ).square().sum(dim=-1)
    ).sum()
    expected_variance_mse = (
        component_weights
        * (
            recovered_variances - terms.diagnostics.codebook_variances
        ).square().sum(dim=-1)
    ).sum()

    torch.testing.assert_close(
        terms.moment_matching_mean_mse,
        expected_mean_mse,
    )
    torch.testing.assert_close(
        terms.moment_matching_variance_mse,
        expected_variance_mse,
    )


def test_sleep_moment_matching_backpropagates_through_recovered_gaussian(
    model,
):
    model.zero_grad(set_to_none=True)
    terms = sleep_objective_terms(
        model,
        batch_size=16,
        generator=torch.Generator().manual_seed(82),
    )
    loss = terms.moment_matching_mean_mse + 1.3 * (
        terms.moment_matching_variance_mse
    )
    loss.backward()

    assert model.recognition.encoder[0].weight.grad is not None
    assert model.recognition.mean_head.weight.grad is not None
    assert model.recognition.raw_variance_head.weight.grad is not None
    assert model.recognition.component_head.weight.grad is None
    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )


def test_sleep_moment_matching_corrects_for_unrepresented_components(
    model,
):
    terms = sleep_objective_terms(
        model,
        batch_size=1,
        generator=torch.Generator().manual_seed(83),
    )
    indices = terms.diagnostics.component_indices
    counts = torch.bincount(indices, minlength=model.num_components)
    active = counts > 0
    assert int(active.sum()) == 1

    means = terms.diagnostics.posterior_means
    variances = terms.diagnostics.posterior_variances
    safe_counts = counts.clamp_min(1).to(means.dtype)
    recovered_means = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, means) / safe_counts.unsqueeze(-1)
    recovered_second = (variances + means.square())
    recovered_second = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, recovered_second) / safe_counts.unsqueeze(-1)
    recovered_variances = recovered_second - recovered_means.square()

    prior_probs = model.generative.codebook.prior_probs.detach().to(
        dtype=torch.float64
    )
    inclusion_probs = 1.0 - (1.0 - prior_probs).pow(indices.numel())
    weights = (prior_probs / inclusion_probs) * active
    weights = weights.to(means.dtype)

    expected_mean_mse = (
        weights
        * (
            recovered_means - terms.diagnostics.codebook_means
        ).square().sum(dim=-1)
    ).sum()
    expected_variance_mse = (
        weights
        * (
            recovered_variances - terms.diagnostics.codebook_variances
        ).square().sum(dim=-1)
    ).sum()

    torch.testing.assert_close(
        terms.moment_matching_mean_mse,
        expected_mean_mse,
    )
    torch.testing.assert_close(
        terms.moment_matching_variance_mse,
        expected_variance_mse,
    )


def test_stratified_sleep_moment_matching_uses_subset_inclusion_weights(
    model,
):
    terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(84),
        component_sampling="stratified",
    )
    indices = terms.diagnostics.component_indices
    counts = torch.bincount(indices, minlength=model.num_components)
    active = counts > 0
    assert int(active.sum()) == 2

    means = terms.diagnostics.posterior_means
    variances = terms.diagnostics.posterior_variances
    safe_counts = counts.clamp_min(1).to(means.dtype)
    recovered_means = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, means) / safe_counts.unsqueeze(-1)
    recovered_second = (variances + means.square())
    recovered_second = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, recovered_second) / safe_counts.unsqueeze(-1)
    recovered_variances = recovered_second - recovered_means.square()

    prior_probs = model.generative.codebook.prior_probs.detach()
    weights = (
        prior_probs * (model.num_components / indices.numel()) * active
    )
    expected_mean_mse = (
        weights
        * (
            recovered_means - terms.diagnostics.codebook_means
        ).square().sum(dim=-1)
    ).sum()
    expected_variance_mse = (
        weights
        * (
            recovered_variances - terms.diagnostics.codebook_variances
        ).square().sum(dim=-1)
    ).sum()

    torch.testing.assert_close(
        terms.moment_matching_mean_mse,
        expected_mean_mse,
    )
    torch.testing.assert_close(
        terms.moment_matching_variance_mse,
        expected_variance_mse,
    )


def test_stratified_sleep_moment_matching_uses_prior_weights_when_covered(
    model,
):
    terms = sleep_objective_terms(
        model,
        batch_size=8,
        generator=torch.Generator().manual_seed(85),
        component_sampling="stratified",
    )
    indices = terms.diagnostics.component_indices
    counts = torch.bincount(indices, minlength=model.num_components)
    assert bool((counts > 0).all())

    means = terms.diagnostics.posterior_means
    variances = terms.diagnostics.posterior_variances
    safe_counts = counts.to(means.dtype)
    recovered_means = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, means) / safe_counts.unsqueeze(-1)
    recovered_second = (variances + means.square())
    recovered_second = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, recovered_second) / safe_counts.unsqueeze(-1)
    recovered_variances = recovered_second - recovered_means.square()

    prior_probs = model.generative.codebook.prior_probs.detach()
    expected_mean_mse = (
        prior_probs
        * (
            recovered_means - terms.diagnostics.codebook_means
        ).square().sum(dim=-1)
    ).sum()
    expected_variance_mse = (
        prior_probs
        * (
            recovered_variances - terms.diagnostics.codebook_variances
        ).square().sum(dim=-1)
    ).sum()

    torch.testing.assert_close(
        terms.moment_matching_mean_mse,
        expected_mean_mse,
    )
    torch.testing.assert_close(
        terms.moment_matching_variance_mse,
        expected_variance_mse,
    )
