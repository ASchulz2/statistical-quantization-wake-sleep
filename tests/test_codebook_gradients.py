import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook


def test_component_gradients_match_analytical_derivatives():
    codebook = StatisticalCodebook(
        num_components=3,
        latent_dim=2,
    ).double()

    target_variances = torch.tensor(
        [
            [0.5, 1.5],
            [2.0, 0.25],
            [1.0, 0.75],
        ],
        dtype=torch.float64,
    )

    with torch.no_grad():
        codebook.means.copy_(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.5, -0.5],
                    [1.0, 1.0],
                ],
                dtype=torch.float64,
            )
        )
        codebook.raw_variances.copy_(
            torch.log(torch.expm1(target_variances - codebook.variance_floor))
        )

    z = torch.tensor([0.2, 0.8], dtype=torch.float64)
    k = 1

    loss = -codebook.log_prob_given_component(z, k)
    loss.backward()

    mean = codebook.means.detach()[k]
    variance = codebook.variances.detach()[k]
    raw_variance = codebook.raw_variances.detach()[k]

    difference = z - mean

    expected_mean_gradient = (mean - z) / variance

    expected_variance_gradient = (
        0.5 / variance
        - 0.5 * difference.square() / variance.square()
    )

    expected_raw_variance_gradient = (
        expected_variance_gradient * torch.sigmoid(raw_variance)
    )

    torch.testing.assert_close(
        codebook.means.grad[k],
        expected_mean_gradient,
    )

    torch.testing.assert_close(
        codebook.raw_variances.grad[k],
        expected_raw_variance_gradient,
    )

    # Only the selected component contributes to this conditional density.
    torch.testing.assert_close(
        codebook.means.grad[[0, 2]],
        torch.zeros(2, 2, dtype=torch.float64),
    )

    torch.testing.assert_close(
        codebook.raw_variances.grad[[0, 2]],
        torch.zeros(2, 2, dtype=torch.float64),
    )