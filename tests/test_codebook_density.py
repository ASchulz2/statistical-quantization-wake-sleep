import math

import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook


def make_codebook() -> StatisticalCodebook:
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=2,
    ).double()

    target_variances = torch.tensor(
        [[0.5, 1.5], [2.0, 0.25]],
        dtype=torch.float64,
    )

    with torch.no_grad():
        codebook.means.copy_(
            torch.tensor(
                [[0.0, 1.0], [-1.0, 0.5]],
                dtype=torch.float64,
            )
        )
        codebook.raw_variances.copy_(
            torch.log(torch.expm1(target_variances - codebook.variance_floor))
        )
        codebook.logits.copy_(
            torch.tensor([0.3, -0.2], dtype=torch.float64)
        )

    return codebook


def test_component_log_probs_match_diagonal_gaussian_formula():
    codebook = make_codebook()

    z = torch.tensor(
        [[0.2, -0.4], [1.0, 0.5]],
        dtype=torch.float64,
    )

    actual = codebook.component_log_probs(z)

    difference = z.unsqueeze(1) - codebook.means.unsqueeze(0)
    variances = codebook.variances.unsqueeze(0)

    expected = -0.5 * (
        math.log(2.0 * math.pi)
        + torch.log(variances)
        + difference.square() / variances
    ).sum(dim=-1)

    assert actual.shape == (2, 2)
    torch.testing.assert_close(actual, expected)


def test_selected_component_log_prob_matches_full_density():
    codebook = make_codebook()

    z = torch.tensor(
        [[0.2, -0.4], [1.0, 0.5]],
        dtype=torch.float64,
    )

    all_log_probs = codebook.component_log_probs(z)
    actual = codebook.log_prob_given_component(z, torch.tensor([0, 1]))

    expected = torch.stack(
        [all_log_probs[0, 0], all_log_probs[1, 1]]
    )

    torch.testing.assert_close(actual, expected)


def test_scalar_component_index_broadcasts_over_batch():
    codebook = make_codebook()

    z = torch.randn(5, 2, dtype=torch.float64)

    actual = codebook.log_prob_given_component(z, 1)
    expected = codebook.component_log_probs(z)[:, 1]

    torch.testing.assert_close(actual, expected)


def test_mixture_log_prob_matches_logsumexp():
    codebook = make_codebook()

    z = torch.tensor(
        [[0.2, -0.4], [1.0, 0.5]],
        dtype=torch.float64,
    )

    expected = torch.logsumexp(
        torch.log(codebook.prior_probs).unsqueeze(0)
        + codebook.component_log_probs(z),
        dim=-1,
    )

    actual = codebook.mixture_log_prob(z)

    torch.testing.assert_close(actual, expected)


def test_prior_probabilities_are_normalized():
    codebook = make_codebook()

    assert codebook.prior_probs.shape == (2,)
    torch.testing.assert_close(
        codebook.prior_probs.sum(),
        torch.tensor(1.0, dtype=torch.float64),
    )