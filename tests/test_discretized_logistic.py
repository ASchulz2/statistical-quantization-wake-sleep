from __future__ import annotations


import pytest
import torch

from statistical_wake_sleep.models.discretized_logistic import (
    DiscretizedLogisticMixture,
)


def _raw_parameters(
    *,
    batch_size: int = 2,
    num_mixtures: int = 3,
    height: int = 4,
    width: int = 5,
    requires_grad: bool = False,
) -> torch.Tensor:
    parameters = 0.1 * torch.randn(
        batch_size,
        10 * num_mixtures,
        height,
        width,
    )
    return parameters.requires_grad_(requires_grad)


def _quantized_rgb(
    batch_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    levels = torch.randint(0, 256, (batch_size, 3, height, width))
    return levels.to(dtype=torch.float32) / 127.5 - 1.0


def test_parameter_tensor_is_parsed_into_rgb_mixture_parameters() -> None:
    num_mixtures = 2
    raw = torch.arange(20 * 2 * 3, dtype=torch.float32).reshape(1, 20, 2, 3)

    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures,
    )

    assert distribution.mixture_logits.shape == (1, 2, 2, 3)
    assert distribution.means.shape == (1, 2, 3, 2, 3)
    assert distribution.log_scales.shape == (1, 2, 3, 2, 3)
    assert distribution.coefficients.shape == (1, 2, 3, 2, 3)
    assert torch.all(
        (distribution.coefficients >= -1.0)
        & (distribution.coefficients <= 1.0)
    )


def test_single_component_log_prob_matches_logistic_bin_mass() -> None:
    raw = torch.zeros(1, 10, 1, 1)
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures=1,
    )
    observation = torch.zeros(1, 3, 1, 1)

    actual = distribution.log_prob(observation)

    one_channel_mass = (
        torch.sigmoid(torch.tensor(1.0 / 255.0))
        - torch.sigmoid(torch.tensor(-1.0 / 255.0))
    )
    expected = 3.0 * torch.log(one_channel_mass)

    torch.testing.assert_close(actual, expected.reshape(1))


def test_log_prob_is_finite_for_all_quantization_boundaries() -> None:
    raw = torch.zeros(2, 30, 2, 2)
    raw[:, 21:30] = -7.0
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures=3,
    )
    observation = torch.tensor(
        [
            [
                [[-1.0, 1.0], [-1.0, 1.0]],
                [[1.0, -1.0], [1.0, -1.0]],
                [[-1.0, -1.0], [1.0, 1.0]],
            ],
            [
                [[0.0, -1.0], [1.0, 0.0]],
                [[-1.0, 0.0], [0.0, 1.0]],
                [[1.0, 1.0], [-1.0, -1.0]],
            ],
        ]
    )

    actual = distribution.log_prob(observation)

    assert actual.shape == (2,)
    assert torch.isfinite(actual).all()



def test_mixture_likelihood_factorizes_over_pixel_locations() -> None:
    raw = _raw_parameters(
        batch_size=1,
        num_mixtures=3,
        height=2,
        width=2,
    )
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures=3,
    )
    observation = _quantized_rgb(1, 2, 2)

    joint_log_prob = distribution.log_prob(observation)
    single_pixel_log_probs = []
    for row in range(2):
        for column in range(2):
            pixel_distribution = DiscretizedLogisticMixture(
                mixture_logits=distribution.mixture_logits[
                    :, :, row : row + 1, column : column + 1
                ],
                means=distribution.means[
                    :, :, :, row : row + 1, column : column + 1
                ],
                log_scales=distribution.log_scales[
                    :, :, :, row : row + 1, column : column + 1
                ],
                coefficients=distribution.coefficients[
                    :, :, :, row : row + 1, column : column + 1
                ],
            )
            single_pixel_log_probs.append(
                pixel_distribution.log_prob(
                    observation[:, :, row : row + 1, column : column + 1]
                )
            )

    torch.testing.assert_close(
        joint_log_prob,
        torch.stack(single_pixel_log_probs).sum(dim=0),
    )


def test_log_prob_returns_one_joint_log_probability_per_image() -> None:
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        _raw_parameters(batch_size=4, height=3, width=6),
        num_mixtures=3,
    )

    log_prob = distribution.log_prob(_quantized_rgb(4, 3, 6))

    assert log_prob.shape == (4,)
    assert torch.isfinite(log_prob).all()


def test_log_prob_backpropagates_finite_gradients_to_all_parameters() -> None:
    raw = _raw_parameters(
        batch_size=3,
        num_mixtures=2,
        height=3,
        width=4,
        requires_grad=True,
    )
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures=2,
    )

    loss = -distribution.log_prob(_quantized_rgb(3, 3, 4)).mean()
    loss.backward()

    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert torch.count_nonzero(raw.grad) > 0


def test_sampling_is_reproducible_quantized_and_in_range() -> None:
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        _raw_parameters(batch_size=5, num_mixtures=4, height=8, width=8),
        num_mixtures=4,
    )

    first = distribution.sample(
        generator=torch.Generator().manual_seed(1234)
    )
    second = distribution.sample(
        generator=torch.Generator().manual_seed(1234)
    )

    assert first.shape == (5, 3, 8, 8)
    assert torch.equal(first, second)
    assert torch.all((first >= -1.0) & (first <= 1.0))

    levels = (first + 1.0) * 127.5
    torch.testing.assert_close(levels, levels.round())


def test_constructor_clamps_log_scales_to_the_stability_floor() -> None:
    raw = _raw_parameters(batch_size=1, num_mixtures=1, height=1, width=1)
    raw[:, 4:7] = -20.0

    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        raw,
        num_mixtures=1,
    )

    assert torch.all(distribution.log_scales >= -7.0)


@pytest.mark.parametrize("num_mixtures", [0, -1, True, 1.5])
def test_parameter_parser_rejects_invalid_mixture_counts(
    num_mixtures: int,
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        DiscretizedLogisticMixture.from_parameter_tensor(
            torch.zeros(1, 10, 2, 2),
            num_mixtures=num_mixtures,
        )


def test_parameter_parser_rejects_wrong_channel_count() -> None:
    with pytest.raises(ValueError, match="Expected 20 parameter channels"):
        DiscretizedLogisticMixture.from_parameter_tensor(
            torch.zeros(1, 19, 2, 2),
            num_mixtures=2,
        )


def test_log_prob_rejects_wrong_shape_and_values_outside_support() -> None:
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        torch.zeros(2, 20, 3, 4),
        num_mixtures=2,
    )

    with pytest.raises(ValueError, match="Expected value shape"):
        distribution.log_prob(torch.zeros(2, 3, 4, 4))

    invalid = torch.zeros(2, 3, 3, 4)
    invalid[0, 0, 0, 0] = 1.01
    with pytest.raises(ValueError, match="lie in"):
        distribution.log_prob(invalid)


def test_log_prob_rejects_nonfinite_observations() -> None:
    distribution = DiscretizedLogisticMixture.from_parameter_tensor(
        torch.zeros(1, 10, 2, 2),
        num_mixtures=1,
    )
    observation = torch.zeros(1, 3, 2, 2)
    observation[0, 0, 0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        distribution.log_prob(observation)
