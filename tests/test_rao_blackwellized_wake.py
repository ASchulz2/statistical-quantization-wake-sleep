
import math

import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    expected_codebook_log_prob,
    rao_blackwellized_wake_objective,
    wake_objective_terms,
)


def make_model() -> WakeSleepModel:
    torch.manual_seed(123)
    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


def make_posterior_statistics(batch_size: int = 5):
    generator = torch.Generator().manual_seed(456)

    responsibilities = torch.softmax(
        torch.randn(batch_size, 4, generator=generator),
        dim=-1,
    )
    means = torch.randn(batch_size, 4, 2, generator=generator)
    variances = (
        torch.rand(batch_size, 4, 2, generator=generator) + 0.5
    )

    return responsibilities, means, variances


def test_posterior_wake_estimator_matches_analytic_alias():
    model = make_model()
    observations = torch.randint(0, 2, (5, 12)).float()

    analytic = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(789),
        codebook_estimator="analytic",
    )
    posterior = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(789),
        codebook_estimator="posterior",
    )

    torch.testing.assert_close(posterior.decoder_nll, analytic.decoder_nll)
    torch.testing.assert_close(
        posterior.categorical_prior_nll,
        analytic.categorical_prior_nll,
    )
    torch.testing.assert_close(posterior.codebook_nll, analytic.codebook_nll)


def test_expected_codebook_log_prob_supports_spatial_assignments():
    model = make_model()
    batch_size, num_positions = 3, 7
    generator = torch.Generator().manual_seed(321)
    responsibilities = torch.softmax(
        torch.randn(batch_size, num_positions, 4, generator=generator),
        dim=-1,
    )
    means = torch.randn(
        batch_size, num_positions, 4, 2, generator=generator
    )
    variances = (
        torch.rand(batch_size, num_positions, 4, 2, generator=generator)
        + 0.2
    )

    expected_log_prob = expected_codebook_log_prob(
        model.generative.codebook,
        responsibilities,
        means,
        variances,
    )

    assert expected_log_prob.shape == (batch_size, num_positions)
    assert torch.isfinite(expected_log_prob).all()

    (-expected_log_prob.sum()).backward()
    assert model.generative.codebook.means.grad is not None
    assert model.generative.codebook.raw_variances.grad is not None


def test_expected_codebook_log_prob_matches_manual_calculation():
    model = make_model()
    responsibilities, means, variances = make_posterior_statistics()

    actual = expected_codebook_log_prob(
        model.generative.codebook,
        responsibilities,
        means,
        variances,
    )

    codebook = model.generative.codebook
    expected = torch.zeros(means.shape[0])

    for n in range(means.shape[0]):
        for k in range(model.num_components):
            component_expectation = -0.5 * (
                math.log(2.0 * math.pi)
                + codebook.variances[k].log()
                + (
                    variances[n, k]
                    + (means[n, k] - codebook.means[k]).square()
                ) / codebook.variances[k]
            ).sum()

            expected[n] += (
                responsibilities[n, k] * component_expectation
            )

    torch.testing.assert_close(actual, expected)


def test_expected_codebook_log_prob_matches_monte_carlo():
    model = make_model()
    responsibilities, means, variances = make_posterior_statistics()

    exact = expected_codebook_log_prob(
        model.generative.codebook,
        responsibilities,
        means,
        variances,
    )

    sample_count = 50_000
    generator = torch.Generator().manual_seed(789)

    noise = torch.randn(
        sample_count,
        *means.shape,
        generator=generator,
    )
    latent_samples = means.unsqueeze(0) + (
        variances.sqrt().unsqueeze(0) * noise
    )

    codebook = model.generative.codebook
    codebook_means = codebook.means.detach()
    codebook_variances = codebook.variances.detach()

    log_densities = -0.5 * (
        math.log(2.0 * math.pi)
        + codebook_variances.log()[None, None, :, :]
        + (
            latent_samples - codebook_means[None, None, :, :]
        ).square() / codebook_variances[None, None, :, :]
    ).sum(dim=-1)

    monte_carlo = (
        responsibilities.unsqueeze(0) * log_densities
    ).sum(dim=-1).mean(dim=0)

    torch.testing.assert_close(
        exact,
        monte_carlo,
        rtol=2e-3,
        atol=2e-2,
    )


def test_expected_codebook_log_prob_has_analytical_moment_gradients():
    model = make_model()
    codebook = model.generative.codebook

    responsibilities, means, variances = make_posterior_statistics()

    responsibilities.requires_grad_()
    means.requires_grad_()
    variances.requires_grad_()

    batch_size = means.shape[0]

    loss = -expected_codebook_log_prob(
        codebook,
        responsibilities,
        means,
        variances,
    ).mean()

    loss.backward()

    masses = responsibilities.detach().sum(dim=0)

    target_means = (
        responsibilities.detach().unsqueeze(-1) * means.detach()
    ).sum(dim=0) / masses.unsqueeze(-1)

    target_variances = (
        responsibilities.detach().unsqueeze(-1)
        * (
            variances.detach()
            + (
                means.detach()
                - codebook.means.detach().unsqueeze(0)
            ).square()
        )
    ).sum(dim=0) / masses.unsqueeze(-1)

    current_variances = codebook.variances.detach()

    expected_mean_gradient = (
        masses.unsqueeze(-1)
        / batch_size
        * (codebook.means.detach() - target_means)
        / current_variances
    )

    expected_variance_gradient = (
        masses.unsqueeze(-1)
        / (2.0 * batch_size)
        * (current_variances - target_variances)
        / current_variances.square()
    )

    expected_raw_variance_gradient = (
        expected_variance_gradient
        * torch.sigmoid(codebook.raw_variances.detach())
    )

    torch.testing.assert_close(
        codebook.means.grad,
        expected_mean_gradient,
    )
    torch.testing.assert_close(
        codebook.raw_variances.grad,
        expected_raw_variance_gradient,
    )

    assert responsibilities.grad is None
    assert means.grad is None
    assert variances.grad is None


def test_rao_blackwellized_wake_objective_updates_only_generative_parameters():
    model = make_model()
    observations = torch.randint(0, 2, (5, 12)).float()
    generator = torch.Generator().manual_seed(42)

    loss = rao_blackwellized_wake_objective(
        model,
        observations,
        generator=generator,
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    assert all(
        parameter.grad is not None
        for parameter in model.generative_parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )


def test_rao_blackwellized_wake_objective_is_reproducible():
    model = make_model()
    observations = torch.randint(0, 2, (5, 12)).float()

    first = rao_blackwellized_wake_objective(
        model,
        observations,
        generator=torch.Generator().manual_seed(42),
    )
    second = rao_blackwellized_wake_objective(
        model,
        observations,
        generator=torch.Generator().manual_seed(42),
    )

    torch.testing.assert_close(first, second)
