
import pytest
import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    WakeObjectiveTerms,
    rao_blackwellized_wake_objective,
    wake_objective,
    wake_objective_terms,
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


def test_sampled_wake_terms_match_manual_calculation(model, observations):
    actual_generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)

    with torch.no_grad():
        indices, latent = model.sample_posterior(
            observations,
            generator=expected_generator,
        )

    log_prior, log_codebook, log_observation = model.log_joint_terms(
        observations,
        latent,
        indices,
    )

    terms = wake_objective_terms(
        model,
        observations,
        generator=actual_generator,
        codebook_estimator="sampled",
    )

    assert isinstance(terms, WakeObjectiveTerms)

    torch.testing.assert_close(
        terms.categorical_prior_nll,
        -log_prior.mean(),
    )
    torch.testing.assert_close(
        terms.codebook_nll,
        -log_codebook.mean(),
    )
    torch.testing.assert_close(
        terms.decoder_nll,
        -log_observation.mean(),
    )
    torch.testing.assert_close(
        terms.total,
        -(log_prior + log_codebook + log_observation).mean(),
    )


def test_legacy_sampled_wake_objective_matches_terms(model, observations):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(8),
        codebook_estimator="sampled",
    )

    legacy_loss = wake_objective(
        model,
        observations,
        generator=torch.Generator().manual_seed(8),
    )

    torch.testing.assert_close(legacy_loss, terms.total)


def test_disabled_codebook_term_is_exactly_zero(model, observations):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(9),
        codebook_estimator="disabled",
    )

    assert terms.codebook_nll.ndim == 0
    assert terms.codebook_nll.item() == 0.0

    torch.testing.assert_close(
        terms.total,
        terms.decoder_nll + terms.categorical_prior_nll,
    )

    legacy_loss = wake_objective_without_codebook(
        model,
        observations,
        generator=torch.Generator().manual_seed(9),
    )

    torch.testing.assert_close(legacy_loss, terms.total)


def test_analytic_codebook_term_matches_legacy_objective(
    model,
    observations,
):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(10),
        codebook_estimator="analytic",
    )

    legacy_loss = rao_blackwellized_wake_objective(
        model,
        observations,
        generator=torch.Generator().manual_seed(10),
    )

    torch.testing.assert_close(legacy_loss, terms.total)


def test_decoder_nll_updates_only_decoder_parameters(model, observations):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(11),
        codebook_estimator="sampled",
    )

    terms.decoder_nll.backward()

    assert all(
        parameter.grad is not None
        for parameter in model.generative.decoder.parameters()
    )

    assert all(
        parameter.grad is None
        for parameter in model.generative.codebook.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )


def test_categorical_prior_nll_updates_only_prior_parameters(
    model,
    observations,
):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(12),
        codebook_estimator="disabled",
    )

    terms.categorical_prior_nll.backward()

    codebook = model.generative.codebook

    assert codebook.logits.grad is not None
    assert codebook.means.grad is None
    assert codebook.raw_variances.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative.decoder.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )


@pytest.mark.parametrize("estimator", ["sampled", "analytic"])
def test_codebook_nll_updates_only_codebook_parameters(
    model,
    observations,
    estimator,
):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(13),
        codebook_estimator=estimator,
    )

    terms.codebook_nll.backward()

    codebook = model.generative.codebook

    assert codebook.means.grad is not None
    assert codebook.raw_variances.grad is not None
    assert codebook.logits.grad is None

    assert all(
        parameter.grad is None
        for parameter in model.generative.decoder.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )


@pytest.mark.parametrize("estimator", ["sampled", "analytic", "disabled"])
def test_all_wake_terms_have_only_generative_gradients(
    model,
    observations,
    estimator,
):
    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(14),
        codebook_estimator=estimator,
    )

    assert torch.isfinite(terms.decoder_nll)
    assert torch.isfinite(terms.categorical_prior_nll)
    assert torch.isfinite(terms.codebook_nll)
    assert torch.isfinite(terms.total)

    terms.total.backward()

    assert all(
        parameter.grad is None
        for parameter in model.recognition_parameters()
    )

    assert any(
        parameter.grad is not None
        for parameter in model.generative_parameters()
    )


def test_wake_terms_reject_invalid_codebook_estimator(model, observations):
    with pytest.raises(ValueError, match="codebook_estimator"):
        wake_objective_terms(
            model,
            observations,
            codebook_estimator="invalid",
        )


def test_spatial_wake_objective_sums_sitewise_prior_and_codebook_terms():
    torch.manual_seed(21)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    observations = torch.randint(0, 2, (2, 784)).float()
    posterior_parameters = model.recognition(observations)

    expected_generator = torch.Generator().manual_seed(123)
    actual_generator = torch.Generator().manual_seed(123)
    with torch.no_grad():
        indices, latent = model.recognition.sample_from_parameters(
            *posterior_parameters,
            generator=expected_generator,
        )

    log_prior, log_codebook, log_observation = model.log_joint_terms(
        observations, latent, indices
    )
    terms = wake_objective_terms(
        model,
        observations,
        generator=actual_generator,
        codebook_estimator="sampled",
        posterior_parameters=posterior_parameters,
    )

    torch.testing.assert_close(terms.categorical_prior_nll, -log_prior.mean())
    torch.testing.assert_close(terms.codebook_nll, -log_codebook.mean())
    torch.testing.assert_close(terms.decoder_nll, -log_observation.mean())


def test_spatial_analytic_codebook_expectation_has_one_value_per_site():
    from statistical_wake_sleep.objectives.wake import expected_codebook_log_prob

    torch.manual_seed(22)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    observations = torch.randint(0, 2, (2, 784)).float()
    logits, means, variances = model.recognition(observations)
    responsibilities = torch.softmax(logits, dim=-1)

    expected = expected_codebook_log_prob(
        model.generative.codebook,
        responsibilities,
        means,
        variances,
    )
    assert expected.shape == (2, 49)
    loss = -expected.sum(dim=-1).mean()
    loss.backward()
    assert model.generative.codebook.means.grad is not None
    assert torch.isfinite(model.generative.codebook.means.grad).all()
