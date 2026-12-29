"""Bernoulli observation model for MLP and convolutional decoders."""

import math
from typing import Literal

import torch
from torch import nn
from torch.distributions import Bernoulli
from torch.nn import functional as F

from .image_geometry import (
    ImageShape,
    resolve_image_shape,
    resolve_spatial_grid_shape,
    spatial_grid_shape,
)
from .networks import (
    ACTIVATION_NAMES,
    BIAS_INIT_NAMES,
    ActivationName,
    BiasInitName,
    WeightInitName,
    create_activation,
    initialize_conv2d_layer,
    initialize_conv_transpose2d_layer,
    initialize_linear_layer,
)

DecoderArchitecture = Literal["mlp", "conv"]
DECODER_ARCHITECTURES = ("mlp", "conv")


class BernoulliDecoder(nn.Module):
    """Decoder defining p_theta(x | z) with flattened Bernoulli observations.

    For convolutional architectures, ``conv_layers`` counts hidden
    convolutional blocks between the latent projection and the output layer.
    The first block upsamples the feature map; additional blocks refine it.
    """

    def __init__(
        self,
        latent_dim: int,
        observation_dim: int = 784,
        hidden_dims: tuple[int, ...] = (256, 512),
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        output_weight_init: WeightInitName = "default",
        output_bias_init: BiasInitName = "default",
        output_bias_value: float = 0.0,
        negative_slope: float = 0.01,
        architecture: DecoderArchitecture = "mlp",
        codebook_structure: str = "global",
        image_shape: ImageShape | None = None,
        conv_layers: int = 1,
        spatial_grid_size: int | None = None,
        conv_channels: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()

        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")
        if (
            isinstance(conv_layers, bool)
            or not isinstance(conv_layers, int)
            or conv_layers <= 0
        ):
            raise ValueError("conv_layers must be a positive integer.")
        if conv_channels is None:
            resolved_conv_channels = (64,) + (32,) * conv_layers
        else:
            if not isinstance(conv_channels, (tuple, list)):
                raise TypeError("conv_channels must be a sequence of positive integers.")
            resolved_conv_channels = tuple(conv_channels)
        if len(resolved_conv_channels) != conv_layers + 1:
            raise ValueError(
                "conv_channels must contain the projection width plus one width per decoder block."
            )
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0
            for width in resolved_conv_channels
        ):
            raise ValueError("conv_channels must contain only positive integers.")
        if codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if codebook_structure != "spatial" and spatial_grid_size is not None:
            raise ValueError(
                "spatial_grid_size can only be set for a spatial codebook."
            )
        if codebook_structure == "spatial" and architecture != "conv":
            raise ValueError("A spatial codebook requires the convolutional decoder.")
        if architecture not in DECODER_ARCHITECTURES:
            raise ValueError(f"Unsupported decoder architecture: {architecture!r}.")
        if activation not in ACTIVATION_NAMES:
            raise ValueError(f"Unsupported decoder activation: {activation!r}.")
        if output_bias_init not in BIAS_INIT_NAMES:
            raise ValueError(
                f"Unsupported output bias initialization: {output_bias_init!r}."
            )
        if (
            isinstance(output_bias_value, bool)
            or not isinstance(output_bias_value, (int, float))
            or not math.isfinite(output_bias_value)
        ):
            raise ValueError("output_bias_value must be finite.")
        resolved_image_shape = (
            resolve_image_shape(image_shape, observation_dim)
            if architecture == "conv"
            else None
        )
        decoder_grid_shape = (
            spatial_grid_shape(resolved_image_shape)
            if resolved_image_shape is not None
            else None
        )
        grid_shape = (
            resolve_spatial_grid_shape(resolved_image_shape, spatial_grid_size)
            if resolved_image_shape is not None and codebook_structure == "spatial"
            else decoder_grid_shape
        )

        self.latent_dim = latent_dim
        self.observation_dim = observation_dim
        self.architecture = architecture
        self.conv_layers = conv_layers
        self.conv_channels = resolved_conv_channels
        self.codebook_structure = codebook_structure
        self.image_shape = resolved_image_shape
        self.grid_shape = grid_shape
        self.decoder_grid_shape = decoder_grid_shape
        self.spatial_grid_size = (
            grid_shape[0] if codebook_structure == "spatial" else None
        )
        self.num_latent_positions = (
            grid_shape[0] * grid_shape[1] if grid_shape is not None else 1
        )

        if architecture == "mlp":
            dimensions = (latent_dim, *hidden_dims, observation_dim)
            layers: list[nn.Module] = []

            for index, (in_features, out_features) in enumerate(
                zip(
                    dimensions[:-1],
                    dimensions[1:],
                    strict=True,
                )
            ):
                linear = nn.Linear(in_features, out_features)
                is_output_layer = index == len(dimensions) - 2

                if is_output_layer:
                    initialize_linear_layer(
                        linear,
                        activation="identity",
                        weight_init=output_weight_init,
                        bias_init=output_bias_init,
                        bias_value=output_bias_value,
                    )
                    layers.append(linear)
                else:
                    initialize_linear_layer(
                        linear,
                        activation=activation,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias_value=bias_value,
                        negative_slope=negative_slope,
                    )
                    layers.append(linear)
                    layers.append(
                        create_activation(
                            activation,
                            negative_slope=negative_slope,
                        )
                    )

            # Keep the original MLP module names and parameter layout so
            # existing MLP checkpoints remain strictly loadable.
            self.network = nn.Sequential(*layers)
        else:
            projection_channels = resolved_conv_channels[0]
            if codebook_structure == "global":
                self.projection = nn.Linear(
                    latent_dim,
                    projection_channels * grid_shape[0] * grid_shape[1],
                )
                initialize_linear_layer(
                    self.projection,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )
                self.projection_activation = create_activation(
                    activation,
                    negative_slope=negative_slope,
                )
            else:
                self.spatial_projection = nn.Conv2d(
                    latent_dim,
                    projection_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                )
                initialize_linear_layer(
                    self.spatial_projection,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )
                self.spatial_projection_activation = create_activation(
                    activation,
                    negative_slope=negative_slope,
                )

            layers: list[nn.Module] = []
            in_channels = projection_channels
            for index, out_channels in enumerate(resolved_conv_channels[1:]):
                if index == 0:
                    convolution = nn.ConvTranspose2d(
                        in_channels,
                        out_channels,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                    )
                    initialize_conv_transpose2d_layer(
                        convolution,
                        activation=activation,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias_value=bias_value,
                        negative_slope=negative_slope,
                    )
                else:
                    convolution = nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                    )
                    initialize_conv2d_layer(
                        convolution,
                        activation=activation,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias_value=bias_value,
                        negative_slope=negative_slope,
                    )
                layers.extend(
                    (
                        convolution,
                        create_activation(
                            activation,
                            negative_slope=negative_slope,
                        ),
                    )
                )
                in_channels = out_channels

            output_layer = nn.ConvTranspose2d(
                in_channels,
                resolved_image_shape[0],
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            )
            initialize_conv_transpose2d_layer(
                output_layer,
                activation="identity",
                weight_init=output_weight_init,
                bias_init="zeros",
            )
            layers.append(output_layer)
            self.network = nn.Sequential(*layers)

            # A spatial output bias is needed to represent independent
            # empirical pixel frequencies before latent-dependent features
            # have learned useful structure.
            self.spatial_output_bias = nn.Parameter(
                torch.zeros((1, *resolved_image_shape))
            )
            if output_bias_init == "constant":
                nn.init.constant_(
                    self.spatial_output_bias,
                    float(output_bias_value),
                )

    @property
    def output_bias(self) -> torch.Tensor:
        """Return the learnable Bernoulli output bias in pixel order."""
        if self.architecture == "mlp":
            output_layer = self.network[-1]
            if (
                not isinstance(output_layer, nn.Linear)
                or output_layer.bias is None
            ):
                raise RuntimeError(
                    "The MLP decoder must have a biased linear output."
                )
            return output_layer.bias

        return self.spatial_output_bias

    @torch.no_grad()
    def initialize_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
        output_weight_std: float = 1e-3,
    ) -> None:
        """Initialize decoder output to empirical Bernoulli pixel means.

        The per-pixel output bias is set to the clipped logit of the empirical
        pixel frequencies. Small nonzero output weights retain a weak
        dependence on the latent representation.
        """
        if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be finite and between 0 and 0.5.")

        if (
            not math.isfinite(output_weight_std)
            or output_weight_std <= 0.0
        ):
            raise ValueError("output_weight_std must be finite and positive.")

        output_bias = self.output_bias
        pixel_means = torch.as_tensor(
            pixel_means,
            dtype=output_bias.dtype,
            device=output_bias.device,
        )

        if pixel_means.shape != (self.observation_dim,):
            raise ValueError(
                f"Expected pixel means with shape ({self.observation_dim},), "
                f"received {tuple(pixel_means.shape)}."
            )

        if not torch.isfinite(pixel_means).all():
            raise ValueError("pixel_means must contain only finite values.")

        if torch.any((pixel_means < 0.0) | (pixel_means > 1.0)):
            raise ValueError("pixel_means must lie in the interval [0, 1].")

        output_layer = self.network[-1]
        if self.architecture == "mlp":
            if not isinstance(output_layer, nn.Linear):
                raise RuntimeError("The MLP decoder output layer must be linear.")
        elif not isinstance(output_layer, nn.ConvTranspose2d):
            raise RuntimeError(
                "The convolutional decoder output layer must be ConvTranspose2d."
            )

        clipped_means = pixel_means.clamp(
            min=epsilon,
            max=1.0 - epsilon,
        )
        output_layer.weight.normal_(
            mean=0.0,
            std=output_weight_std,
        )
        output_bias.copy_(torch.logit(clipped_means).reshape_as(output_bias))

    @torch.no_grad()
    def initialize_output_bias_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
    ) -> None:
        """Initialize only the Bernoulli output bias from empirical pixel means."""
        if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be finite and in (0, 0.5).")

        if pixel_means.ndim != 1:
            raise ValueError("pixel_means must be a one-dimensional tensor.")

        if pixel_means.numel() != self.observation_dim:
            raise ValueError("pixel_means must match the decoder output dimension.")

        if not torch.isfinite(pixel_means).all():
            raise ValueError("pixel_means must contain only finite values.")

        if torch.any((pixel_means < 0.0) | (pixel_means > 1.0)):
            raise ValueError("pixel_means must lie in [0, 1].")

        output_bias = self.output_bias
        means = pixel_means.to(
            device=output_bias.device,
            dtype=output_bias.dtype,
        )
        output_bias.copy_(
            torch.logit(
                means.clamp(epsilon, 1.0 - epsilon).reshape_as(output_bias)
            )
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return flattened Bernoulli logits for the observation distribution."""
        if z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension {self.latent_dim}, "
                f"received {z.shape[-1]}."
            )

        if self.architecture == "mlp":
            return self.network(z)

        if self.codebook_structure == "spatial":
            expected_positions = self.grid_shape[0] * self.grid_shape[1]
            if z.ndim != 3 or z.shape[1:] != (
                expected_positions,
                self.latent_dim,
            ):
                raise ValueError(
                    "Spatial latents must have shape "
                    f"(batch_size, {expected_positions}, latent_dim)."
                )
            features = z.reshape(
                z.shape[0], *self.grid_shape, self.latent_dim
            ).permute(0, 3, 1, 2)
            features = self.spatial_projection_activation(
                self.spatial_projection(features)
            )
            if tuple(features.shape[-2:]) != self.decoder_grid_shape:
                features = F.interpolate(
                    features,
                    size=self.decoder_grid_shape,
                    mode="bilinear",
                    align_corners=False,
                )
            logits = self.network(features) + self.spatial_output_bias
            return logits.reshape(z.shape[0], self.observation_dim)

        leading_shape = z.shape[:-1]
        features = self.projection_activation(
            self.projection(z.reshape(-1, self.latent_dim))
        )
        features = features.reshape(-1, self.conv_channels[0], *self.grid_shape)
        logits = self.network(features) + self.spatial_output_bias

        return logits.reshape(*leading_shape, self.observation_dim)

    def distribution(self, z: torch.Tensor) -> Bernoulli:
        """Construct p_theta(x | z)."""
        return Bernoulli(logits=self.forward(z))

    def log_prob(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate log p_theta(x | z), summing over observation dimensions."""
        logits = self.forward(z)

        if x.shape != logits.shape:
            raise ValueError(
                f"Expected observation shape {tuple(logits.shape)}, "
                f"received {tuple(x.shape)}."
            )

        return Bernoulli(logits=logits).log_prob(x).sum(dim=-1)

    def sample(
        self,
        z: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate Bernoulli observations conditioned on z."""
        probabilities = self.distribution(z).probs

        return torch.bernoulli(
            probabilities,
            generator=generator,
        )
