"""Activation functions and initialization utilities for neural networks."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

ArchitectureName = Literal["mlp", "conv"]
ARCHITECTURE_NAMES = ("mlp", "conv")

ActivationName = Literal[
    "relu",
    "leaky_relu",
    "gelu",
    "silu",
    "tanh",
    "identity",
]

WeightInitName = Literal[
    "default",
    "auto",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
]

BiasInitName = Literal[
    "default",
    "zeros",
    "constant",
]

ACTIVATION_NAMES = (
    "relu",
    "leaky_relu",
    "gelu",
    "silu",
    "tanh",
    "identity",
)

WEIGHT_INIT_NAMES = (
    "default",
    "auto",
    "xavier_uniform",
    "xavier_normal",
    "kaiming_uniform",
    "kaiming_normal",
    "orthogonal",
)

BIAS_INIT_NAMES = (
    "default",
    "zeros",
    "constant",
)

_ACTIVATIONS = frozenset(ACTIVATION_NAMES)
_WEIGHT_INITIALIZATIONS = frozenset(WEIGHT_INIT_NAMES)
_BIAS_INITIALIZATIONS = frozenset(BIAS_INIT_NAMES)

def create_activation(
    name: ActivationName,
    *,
    negative_slope: float = 0.01,
) -> nn.Module:
    """Create a configured hidden-layer activation."""
    if name not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {name!r}.")

    if (
        isinstance(negative_slope, bool)
        or not isinstance(negative_slope, (int, float))
        or not math.isfinite(negative_slope)
        or negative_slope < 0.0
    ):
        raise ValueError("negative_slope must be finite and nonnegative.")

    if name == "relu":
        return nn.ReLU()

    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=float(negative_slope))

    if name == "gelu":
        return nn.GELU()

    if name == "silu":
        return nn.SiLU()

    if name == "tanh":
        return nn.Tanh()

    return nn.Identity()


def _xavier_gain(
    activation: ActivationName,
    negative_slope: float,
) -> float:
    """Return an activation-compatible Xavier gain."""
    if activation == "relu":
        return nn.init.calculate_gain("relu")

    if activation == "leaky_relu":
        return nn.init.calculate_gain(
            "leaky_relu",
            negative_slope,
        )

    if activation == "tanh":
        return nn.init.calculate_gain("tanh")

    return 1.0


def _kaiming_parameters(
    activation: ActivationName,
    negative_slope: float,
) -> tuple[float, str]:
    """Return the Kaiming parameters associated with an activation."""
    if activation == "relu":
        return 0.0, "relu"

    if activation == "leaky_relu":
        return negative_slope, "leaky_relu"

    if activation == "tanh":
        return 0.0, "tanh"

    # GELU, SiLU and identity use conservative linear fan-in scaling.
    return 0.0, "linear"


def initialize_linear_layer(
    layer: nn.Linear | nn.Conv2d | nn.ConvTranspose2d,
    *,
    activation: ActivationName = "relu",
    weight_init: WeightInitName = "auto",
    bias_init: BiasInitName = "default",
    negative_slope: float = 0.01,
    bias_value: float = 0.0,
) -> None:
    """Initialize a linear, convolutional, or transposed-convolution layer's weights and biases."""
    if not isinstance(
        layer,
        (nn.Linear, nn.Conv2d, nn.ConvTranspose2d),
    ):
        raise TypeError(
            "layer must be an nn.Linear, nn.Conv2d, or nn.ConvTranspose2d instance."
        )

    if activation not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {activation!r}.")

    if weight_init not in _WEIGHT_INITIALIZATIONS:
        raise ValueError(f"Unsupported weight initialization: {weight_init!r}.")

    if bias_init not in _BIAS_INITIALIZATIONS:
        raise ValueError(f"Unsupported bias initialization: {bias_init!r}.")

    if (
        isinstance(negative_slope, bool)
        or not isinstance(negative_slope, (int, float))
        or not math.isfinite(negative_slope)
        or negative_slope < 0.0
    ):
        raise ValueError("negative_slope must be finite and nonnegative.")

    if (
        isinstance(bias_value, bool)
        or not isinstance(bias_value, (int, float))
        or not math.isfinite(bias_value)
    ):
        raise ValueError("bias_value must be finite.")

    negative_slope = float(negative_slope)

    if weight_init == "auto":
        if activation in {"relu", "leaky_relu"}:
            weight_init = "kaiming_normal"
        else:
            weight_init = "xavier_uniform"

    gain = _xavier_gain(activation, negative_slope)

    with torch.no_grad():
        if weight_init == "xavier_uniform":
            nn.init.xavier_uniform_(layer.weight, gain=gain)

        elif weight_init == "xavier_normal":
            nn.init.xavier_normal_(layer.weight, gain=gain)

        elif weight_init in {"kaiming_uniform", "kaiming_normal"}:
            slope, nonlinearity = _kaiming_parameters(
                activation,
                negative_slope,
            )

            initializer = (
                nn.init.kaiming_uniform_
                if weight_init == "kaiming_uniform"
                else nn.init.kaiming_normal_
            )

            initializer(
                layer.weight,
                a=slope,
                mode="fan_in",
                nonlinearity=nonlinearity,
            )

        elif weight_init == "orthogonal":
            nn.init.orthogonal_(layer.weight, gain=gain)

        # "default" intentionally preserves the layer's initialization.

        if layer.bias is not None:
            if bias_init == "zeros":
                nn.init.zeros_(layer.bias)

            elif bias_init == "constant":
                nn.init.constant_(layer.bias, float(bias_value))

            # "default" intentionally preserves the layer's bias.


def initialize_conv2d_layer(
    layer: nn.Conv2d,
    *,
    activation: ActivationName = "relu",
    weight_init: WeightInitName = "auto",
    bias_init: BiasInitName = "default",
    negative_slope: float = 0.01,
    bias_value: float = 0.0,
) -> None:
    """Initialize a convolutional layer's weights and biases."""
    if not isinstance(layer, nn.Conv2d):
        raise TypeError("layer must be an nn.Conv2d instance.")

    initialize_linear_layer(
        layer,
        activation=activation,
        weight_init=weight_init,
        bias_init=bias_init,
        negative_slope=negative_slope,
        bias_value=bias_value,
    )


def initialize_conv_transpose2d_layer(
    layer: nn.ConvTranspose2d,
    *,
    activation: ActivationName = "relu",
    weight_init: WeightInitName = "auto",
    bias_init: BiasInitName = "default",
    negative_slope: float = 0.01,
    bias_value: float = 0.0,
) -> None:
    """Initialize a transposed-convolution layer's weights and biases."""
    if not isinstance(layer, nn.ConvTranspose2d):
        raise TypeError("layer must be an nn.ConvTranspose2d instance.")

    initialize_linear_layer(
        layer,
        activation=activation,
        weight_init=weight_init,
        bias_init=bias_init,
        negative_slope=negative_slope,
        bias_value=bias_value,
    )
def initialize_linear_layers(
    module: nn.Module,
    *,
    activation: ActivationName = "relu",
    weight_init: WeightInitName = "auto",
    bias_init: BiasInitName = "default",
    negative_slope: float = 0.01,
    bias_value: float = 0.0,
) -> None:
    """Initialize all linear layers contained in a module."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            initialize_linear_layer(
                layer,
                activation=activation,
                weight_init=weight_init,
                bias_init=bias_init,
                negative_slope=negative_slope,
                bias_value=bias_value,
            )