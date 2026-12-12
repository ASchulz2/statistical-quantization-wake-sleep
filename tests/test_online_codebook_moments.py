import pytest
import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook
from statistical_wake_sleep.training import OnlineCodebookMomentUpdater


def make_codebook() -> StatisticalCodebook:
    torch.manual_seed(7)
    return StatisticalCodebook(
        num_components=2,
        latent_dim=2,
        variance_floor=1e-4,
        initial_variance=1.0,
    )


def test_online_moments_match_responsibility_weighted_batch_moments():
    codebook = make_codebook()
    updater = OnlineCodebookMomentUpdater(
        decay=0.0,
        min_effective_mass=0.1,
        reference_batch_size=3,
        variance_epsilon=1e-5,
    )

    responsibilities = torch.tensor(
        [
            [1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0],
        ]
    )
    means = torch.tensor(
        [
            [[0.0, 1.0], [4.0, 5.0]],
            [[2.0, 3.0], [6.0, 7.0]],
            [[8.0, 9.0], [10.0, 11.0]],
        ]
    )
    variances = torch.tensor(
        [
            [[1.0, 2.0], [0.5, 0.5]],
            [[3.0, 4.0], [1.5, 2.5]],
            [[0.2, 0.4], [3.0, 4.0]],
        ]
    )

    updated = updater.update(
        codebook,
        responsibilities,
        means,
        variances,
    )

    expected_mass = responsibilities.sum(dim=0)
    expected_means = (
        responsibilities.unsqueeze(-1) * means
    ).sum(dim=0) / expected_mass.unsqueeze(-1)
    expected_second = (
        responsibilities.unsqueeze(-1) * (variances + means.square())
    ).sum(dim=0) / expected_mass.unsqueeze(-1)
    expected_variances = expected_second - expected_means.square()

    assert updated.tolist() == [True, True]
    torch.testing.assert_close(codebook.means, expected_means)
    torch.testing.assert_close(
        codebook.variances,
        expected_variances.clamp_min(codebook.variance_floor + 1e-5),
    )


def test_online_moments_use_batch_size_adjusted_ema_decay():
    codebook = make_codebook()
    updater = OnlineCodebookMomentUpdater(
        decay=0.81,
        min_effective_mass=1e-8,
        reference_batch_size=2,
    )

    first_weights = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    first_means = torch.zeros(2, 2, 2)
    first_variances = torch.ones(2, 2, 2)
    updater.update(codebook, first_weights, first_means, first_variances)

    second_weights = torch.tensor([[0.0, 1.0]])
    second_means = torch.full((1, 2, 2), 2.0)
    second_variances = torch.full((1, 2, 2), 3.0)
    updater.update(codebook, second_weights, second_means, second_variances)

    batch_decay = 0.81 ** 0.5
    expected_mass = (
        batch_decay * torch.tensor([2.0, 0.0])
        + torch.tensor([0.0, 1.0])
    )
    torch.testing.assert_close(
        updater._mass_ema,
        expected_mass.to(dtype=torch.float64),
    )


def test_low_effective_mass_components_are_left_unchanged():
    codebook = make_codebook()
    with torch.no_grad():
        codebook.means.fill_(3.0)
        codebook.raw_variances.fill_(0.5)
    means_before = codebook.means.detach().clone()
    raw_variances_before = codebook.raw_variances.detach().clone()

    updater = OnlineCodebookMomentUpdater(
        decay=0.0,
        min_effective_mass=10.0,
        reference_batch_size=2,
    )
    responsibilities = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    means = torch.zeros(2, 2, 2)
    variances = torch.ones(2, 2, 2)

    updated = updater.update(codebook, responsibilities, means, variances)

    assert updated.tolist() == [False, False]
    torch.testing.assert_close(codebook.means, means_before)
    torch.testing.assert_close(codebook.raw_variances, raw_variances_before)


def test_online_moment_state_round_trip_preserves_next_update():
    source_codebook = make_codebook()
    target_codebook = make_codebook()
    source = OnlineCodebookMomentUpdater(
        decay=0.9,
        min_effective_mass=0.1,
        reference_batch_size=4,
    )
    target = OnlineCodebookMomentUpdater(
        decay=0.9,
        min_effective_mass=0.1,
        reference_batch_size=4,
    )

    responsibilities = torch.tensor(
        [[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.5, 0.5]]
    )
    means = torch.randn(4, 2, 2)
    variances = torch.rand(4, 2, 2) + 0.2

    source.update(source_codebook, responsibilities, means, variances)
    target.load_state_dict(source.state_dict(), target_codebook)

    target_mass_before = target._mass_ema.clone()
    next_means = means + 0.5
    source.update(source_codebook, responsibilities, next_means, variances)
    torch.testing.assert_close(target._mass_ema, target_mass_before)
    target.update(target_codebook, responsibilities, next_means, variances)

    torch.testing.assert_close(source_codebook.means, target_codebook.means)
    torch.testing.assert_close(
        source_codebook.raw_variances,
        target_codebook.raw_variances,
    )
    assert source.num_updates == target.num_updates


@pytest.mark.parametrize(
    "decay",
    [-0.1, 1.0, float("nan"), float("inf"), True],
)
def test_online_moment_updater_rejects_invalid_decay(decay):
    with pytest.raises(ValueError, match="decay"):
        OnlineCodebookMomentUpdater(decay=decay)


def test_online_moment_updater_rejects_invalid_posterior_shapes():
    codebook = make_codebook()
    updater = OnlineCodebookMomentUpdater()

    with pytest.raises(ValueError, match="posterior_means"):
        updater.update(
            codebook,
            torch.ones(3, 2) / 2,
            torch.zeros(3, 2, 3),
            torch.ones(3, 2, 2),
        )


def test_online_moment_updater_rejects_invalid_responsibilities():
    codebook = make_codebook()
    updater = OnlineCodebookMomentUpdater()

    with pytest.raises(ValueError, match="sum to one"):
        updater.update(
            codebook,
            torch.ones(3, 2),
            torch.zeros(3, 2, 2),
            torch.ones(3, 2, 2),
        )


def test_online_moments_flatten_spatial_assignment_axes():
    codebook = make_codebook()
    updater = OnlineCodebookMomentUpdater(
        decay=0.0,
        min_effective_mass=0.1,
        reference_batch_size=6,
        variance_epsilon=1e-5,
    )
    responsibilities = torch.tensor(
        [
            [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]],
            [[0.8, 0.2], [0.3, 0.7], [0.0, 1.0]],
        ]
    )
    means = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2) / 5
    variances = torch.full_like(means, 0.7)

    updated = updater.update(
        codebook, responsibilities, means, variances
    )

    flat_weights = responsibilities.reshape(-1, 2)
    flat_means = means.reshape(-1, 2, 2)
    flat_variances = variances.reshape(-1, 2, 2)
    mass = flat_weights.sum(dim=0)
    expected_means = (
        flat_weights.unsqueeze(-1) * flat_means
    ).sum(dim=0) / mass.unsqueeze(-1)
    expected_second = (
        flat_weights.unsqueeze(-1)
        * (flat_variances + flat_means.square())
    ).sum(dim=0) / mass.unsqueeze(-1)
    expected_variances = expected_second - expected_means.square()

    assert updated.tolist() == [True, True]
    torch.testing.assert_close(codebook.means, expected_means)
    torch.testing.assert_close(
        codebook.variances,
        expected_variances.clamp_min(codebook.variance_floor + 1e-5),
    )
