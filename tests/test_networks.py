import pytest
import torch
from torch import nn

from statistical_wake_sleep.models.networks import (
    create_activation,
    initialize_conv2d_layer,
    initialize_linear_layer,
    initialize_linear_layers,
)


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("relu", nn.ReLU),
        ("leaky_relu", nn.LeakyReLU),
        ("gelu", nn.GELU),
        ("silu", nn.SiLU),
        ("tanh", nn.Tanh),
        ("identity", nn.Identity),
    ],
)
def test_create_activation(name, expected_type):
    activation = create_activation(name)

    assert isinstance(activation, expected_type)


def test_leaky_relu_uses_configured_negative_slope():
    activation = create_activation(
        "leaky_relu",
        negative_slope=0.2,
    )

    assert activation.negative_slope == 0.2


def test_create_activation_rejects_invalid_name():
    with pytest.raises(ValueError, match="Unsupported activation"):
        create_activation("invalid")


def test_create_activation_rejects_invalid_negative_slope():
    with pytest.raises(ValueError, match="negative_slope"):
        create_activation("leaky_relu", negative_slope=-0.1)


@pytest.mark.parametrize(
    "weight_init",
    [
        "default",
        "auto",
        "xavier_uniform",
        "xavier_normal",
        "kaiming_uniform",
        "kaiming_normal",
        "orthogonal",
    ],
)
def test_linear_initialization_produces_finite_weights(weight_init):
    layer = nn.Linear(16, 8)

    initialize_linear_layer(
        layer,
        activation="leaky_relu",
        weight_init=weight_init,
        bias_init="zeros",
    )

    assert torch.isfinite(layer.weight).all()
    assert torch.isfinite(layer.bias).all()
    assert torch.count_nonzero(layer.weight) > 0

    torch.testing.assert_close(
        layer.bias,
        torch.zeros_like(layer.bias),
    )


def test_auto_initialization_supports_all_activations():
    for activation in (
        "relu",
        "leaky_relu",
        "gelu",
        "silu",
        "tanh",
        "identity",
    ):
        layer = nn.Linear(16, 8)

        initialize_linear_layer(
            layer,
            activation=activation,
            weight_init="auto",
        )

        assert torch.isfinite(layer.weight).all()


def test_constant_bias_initialization():
    layer = nn.Linear(4, 3)

    initialize_linear_layer(
        layer,
        bias_init="constant",
        bias_value=0.25,
    )

    torch.testing.assert_close(
        layer.bias,
        torch.full_like(layer.bias, 0.25),
    )


def test_default_initialization_preserves_existing_parameters():
    layer = nn.Linear(4, 3)

    with torch.no_grad():
        layer.weight.fill_(0.25)
        layer.bias.fill_(0.5)

    initialize_linear_layer(
        layer,
        weight_init="default",
        bias_init="default",
    )

    torch.testing.assert_close(
        layer.weight,
        torch.full_like(layer.weight, 0.25),
    )
    torch.testing.assert_close(
        layer.bias,
        torch.full_like(layer.bias, 0.5),
    )


def test_initialize_linear_layers_visits_all_linear_layers():
    network = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 3),
    )

    initialize_linear_layers(
        network,
        weight_init="xavier_uniform",
        bias_init="zeros",
    )

    for layer in network:
        if isinstance(layer, nn.Linear):
            torch.testing.assert_close(
                layer.bias,
                torch.zeros_like(layer.bias),
            )


def test_conv2d_initialization_supports_configured_weights_and_biases():
    layer = nn.Conv2d(1, 4, kernel_size=3)

    initialize_conv2d_layer(
        layer,
        activation="relu",
        weight_init="kaiming_normal",
        bias_init="constant",
        bias_value=0.25,
    )

    assert torch.isfinite(layer.weight).all()
    assert torch.isfinite(layer.bias).all()
    assert torch.count_nonzero(layer.weight) > 0
    torch.testing.assert_close(
        layer.bias,
        torch.full_like(layer.bias, 0.25),
    )
