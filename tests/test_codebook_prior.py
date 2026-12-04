
import math

import pytest
import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook


def test_learned_prior_is_trainable_by_default():
    codebook = StatisticalCodebook(
        num_components=4,
        latent_dim=2,
    )

    assert codebook.learnable_prior is True
    assert codebook.logits.requires_grad is True

    with torch.no_grad():
        codebook.logits.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    assert not torch.allclose(
        codebook.prior_probs,
        torch.full((4,), 0.25),
    )


def test_uniform_prior_probabilities_are_exactly_equal():
    codebook = StatisticalCodebook(
        num_components=32,
        latent_dim=2,
        learnable_prior=False,
    )

    expected = torch.full((32,), 1.0 / 32)

    assert codebook.learnable_prior is False
    assert codebook.logits.requires_grad is False

    torch.testing.assert_close(codebook.prior_probs, expected)
    torch.testing.assert_close(
        codebook.prior_probs.sum(),
        torch.tensor(1.0),
    )


def test_uniform_log_prior_is_constant():
    codebook = StatisticalCodebook(
        num_components=4,
        latent_dim=2,
        learnable_prior=False,
    )

    indices = torch.tensor([0, 1, 2, 3])

    expected = torch.full((4,), -math.log(4))
    actual = codebook.log_prior(indices)

    torch.testing.assert_close(actual, expected)


def test_uniform_prior_is_independent_of_frozen_logits():
    codebook = StatisticalCodebook(
        num_components=4,
        latent_dim=2,
        learnable_prior=False,
    )

    with torch.no_grad():
        codebook.logits.copy_(torch.tensor([10.0, 0.0, -5.0, -10.0]))

    expected = torch.full((4,), 0.25)

    torch.testing.assert_close(codebook.prior_probs, expected)


def test_uniform_mixture_density_uses_uniform_weights():
    codebook = StatisticalCodebook(
        num_components=4,
        latent_dim=2,
        learnable_prior=False,
    )

    z = torch.tensor([[0.2, -0.4], [1.0, 0.5]])

    expected = torch.logsumexp(
        codebook.component_log_probs(z) - math.log(4),
        dim=-1,
    )

    actual = codebook.mixture_log_prob(z)

    torch.testing.assert_close(actual, expected)


def test_invalid_prior_mode_is_rejected():
    with pytest.raises(TypeError, match="learnable_prior must be a boolean"):
        StatisticalCodebook(
            num_components=4,
            latent_dim=2,
            learnable_prior=1,
        )
