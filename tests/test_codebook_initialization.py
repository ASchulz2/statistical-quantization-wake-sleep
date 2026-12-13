import pytest
import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook


def test_posterior_moment_initialization_matches_weighted_gaussian_moments():
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=1,
        variance_floor=1e-4,
        mean_init_std=0.0,
    )

    original_logits = codebook.logits.detach().clone()

    responsibilities = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )

    posterior_means = torch.tensor(
        [
            [[0.0], [0.0]],
            [[2.0], [0.0]],
            [[0.0], [10.0]],
            [[0.0], [14.0]],
        ]
    )

    posterior_variances = torch.tensor(
        [
            [[1.0], [1.0]],
            [[1.0], [1.0]],
            [[1.0], [4.0]],
            [[1.0], [4.0]],
        ]
    )

    masses = codebook.initialize_from_posterior_moments(
        responsibilities,
        posterior_means,
        posterior_variances,
        shrinkage_strength=0.0,
    )

    torch.testing.assert_close(masses, torch.tensor([2.0, 2.0]))

    torch.testing.assert_close(
        codebook.means,
        torch.tensor([[1.0], [12.0]]),
    )

    torch.testing.assert_close(
        codebook.variances,
        torch.tensor([[2.0], [8.0]]),
    )

    # The categorical prior must remain untouched.
    torch.testing.assert_close(codebook.logits, original_logits)


def test_posterior_moment_initialization_shrinks_unused_components():
    codebook = StatisticalCodebook(
        num_components=3,
        latent_dim=2,
    )

    responsibilities = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )

    posterior_means = torch.randn(3, 3, 2)
    posterior_variances = torch.rand(3, 3, 2) + 0.5

    codebook.initialize_from_posterior_moments(
        responsibilities,
        posterior_means,
        posterior_variances,
        shrinkage_strength=10.0,
    )

    assert torch.isfinite(codebook.means).all()
    assert torch.isfinite(codebook.variances).all()
    assert torch.all(codebook.variances > codebook.variance_floor)

    # Completely unused components shrink to the global mean.
    global_mean = (
        responsibilities.unsqueeze(-1) * posterior_means
    ).sum(dim=(0, 1)) / responsibilities.sum()

    torch.testing.assert_close(
        codebook.means[1],
        global_mean,
    )
    torch.testing.assert_close(
        codebook.means[2],
        global_mean,
    )


def test_posterior_moment_initialization_rejects_invalid_shapes():
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=2,
    )

    responsibilities = torch.full((4, 2), 0.5)
    means = torch.zeros(4, 2, 2)
    variances = torch.ones(4, 2, 2)

    with pytest.raises(ValueError, match="posterior_means"):
        codebook.initialize_from_posterior_moments(
            responsibilities,
            torch.zeros(4, 2, 1),
            variances,
        )

    with pytest.raises(ValueError, match="sum to one"):
        codebook.initialize_from_posterior_moments(
            torch.full((4, 2), 0.2),
            means,
            variances,
        )


def test_posterior_moment_initialization_rejects_invalid_values():
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=2,
    )

    responsibilities = torch.full((4, 2), 0.5)
    means = torch.zeros(4, 2, 2)
    variances = torch.ones(4, 2, 2)

    invalid_variances = variances.clone()
    invalid_variances[0, 0, 0] = 0.0

    with pytest.raises(ValueError, match="positive"):
        codebook.initialize_from_posterior_moments(
            responsibilities,
            means,
            invalid_variances,
        )

    with pytest.raises(ValueError, match="shrinkage_strength"):
        codebook.initialize_from_posterior_moments(
            responsibilities,
            means,
            variances,
            shrinkage_strength=-1.0,
        )

def test_unused_component_variance_shrinks_to_pooled_within_variance():
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=1,
        variance_floor=1e-4,
    )

    responsibilities = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    )

    posterior_means = torch.tensor(
        [
            [[0.0], [10.0]],
            [[2.0], [20.0]],
            [[4.0], [30.0]],
        ]
    )

    posterior_variances = torch.ones(3, 2, 1)

    codebook.initialize_from_posterior_moments(
        responsibilities,
        posterior_means,
        posterior_variances,
        shrinkage_strength=10.0,
    )

    # Component 0 has mean 2 and variance 1 + 8/3.
    expected_pooled_variance = torch.tensor([[11.0 / 3.0]])

    torch.testing.assert_close(
        codebook.variances[1:2],
        expected_pooled_variance,
    )


def test_posterior_moment_initialization_flattens_spatial_sites():
    codebook = StatisticalCodebook(
        num_components=2,
        latent_dim=2,
        mean_init_std=0.0,
    )
    responsibilities = torch.tensor(
        [
            [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]],
            [[0.8, 0.2], [0.3, 0.7], [0.0, 1.0]],
        ]
    )
    means = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 4
    variances = torch.full_like(means, 0.8)

    masses = codebook.initialize_from_posterior_moments(
        responsibilities,
        means,
        variances,
        shrinkage_strength=0.0,
    )

    flat_weights = responsibilities.reshape(-1, 2)
    flat_means = means.reshape(-1, 2, 2)
    flat_variances = variances.reshape(-1, 2, 2)
    expected_mass = flat_weights.sum(dim=0)
    expected_means = (
        flat_weights.unsqueeze(-1) * flat_means
    ).sum(dim=0) / expected_mass.unsqueeze(-1)
    expected_second = (
        flat_weights.unsqueeze(-1)
        * (flat_variances + flat_means.square())
    ).sum(dim=0) / expected_mass.unsqueeze(-1)
    expected_variances = expected_second - expected_means.square()

    torch.testing.assert_close(masses, expected_mass)
    torch.testing.assert_close(codebook.means, expected_means)
    torch.testing.assert_close(codebook.variances, expected_variances)
