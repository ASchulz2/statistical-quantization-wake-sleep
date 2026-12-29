"""Convolutional decoder for discretized RGB logistic mixtures."""

from __future__ import annotations

import math

import torch
from torch import nn

from .discretized_logistic import DiscretizedLogisticMixture
from .image_geometry import (
    ImageShape,
    resolve_image_shape,
    resolve_spatial_grid_shape,
    spatial_downsampling_stages,
    spatial_grid_shape,
)
from .multiscale import SpatialPyramidDecoder, default_multiscale_channels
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


class DiscretizedLogisticMixtureDecoder(nn.Module):
    """Decoder defining a discretized mixture-of-logistics RGB likelihood.

    The decoder returns raw parameter maps with 10 * num_mixtures channels.
    Its public observation interface uses flattened channel-first images;
    the distribution itself receives (batch, 3, height, width) tensors in
    the interval [-1, 1]. The ``conv_layers`` argument controls the hidden
    convolutional blocks between the latent projection and the output layer.
    """

    def __init__(
        self,
        latent_dim: int,
        observation_dim: int,
        image_shape: ImageShape,
        num_mixtures: int = 5,
        codebook_structure: str = "spatial",
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        output_weight_init: WeightInitName = "default",
        output_bias_init: BiasInitName = "zeros",
        output_bias_value: float = 0.0,
        negative_slope: float = 0.01,
        conv_layers: int = 1,
        spatial_grid_size: int | None = None,
        conv_channels: tuple[int, ...] | None = None,
        convs_per_scale: int = 1,
        conv_kernel_size: int = 3,
        upsampling_mode: str = "nearest",
        shared_latent: bool = False,
    ) -> None:
        super().__init__()

        if (
            isinstance(latent_dim, bool)
            or not isinstance(latent_dim, int)
            or latent_dim <= 0
        ):
            raise ValueError("latent_dim must be a positive integer.")
        if (
            isinstance(num_mixtures, bool)
            or not isinstance(num_mixtures, int)
            or num_mixtures <= 0
        ):
            raise ValueError("num_mixtures must be a positive integer.")
        if (
            isinstance(conv_layers, bool)
            or not isinstance(conv_layers, int)
            or conv_layers <= 0
        ):
            raise ValueError("conv_layers must be a positive integer.")
        if codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if not isinstance(shared_latent, bool):
            raise TypeError("shared_latent must be a boolean.")
        if shared_latent and codebook_structure != "spatial":
            raise ValueError("A shared latent requires a spatial decoder.")
        if codebook_structure != "spatial" and spatial_grid_size is not None:
            raise ValueError(
                "spatial_grid_size can only be set for a spatial codebook."
            )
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

        resolved_image_shape = resolve_image_shape(image_shape, observation_dim)
        if resolved_image_shape[0] != DiscretizedLogisticMixture.channels:
            raise ValueError(
                "The discretized logistic mixture decoder requires three RGB channels."
            )

        decoder_grid_shape = spatial_grid_shape(resolved_image_shape)
        grid_shape = (
            resolve_spatial_grid_shape(resolved_image_shape, spatial_grid_size)
            if codebook_structure == "spatial"
            else decoder_grid_shape
        )

        if (
            isinstance(convs_per_scale, bool)
            or not isinstance(convs_per_scale, int)
            or convs_per_scale <= 0
        ):
            raise ValueError("convs_per_scale must be a positive integer.")
        if (
            isinstance(conv_kernel_size, bool)
            or not isinstance(conv_kernel_size, int)
            or conv_kernel_size <= 0
            or conv_kernel_size % 2 == 0
        ):
            raise ValueError("conv_kernel_size must be a positive odd integer.")
        if upsampling_mode not in {"nearest", "bilinear"}:
            raise ValueError("upsampling_mode must be 'nearest' or 'bilinear'.")

        if codebook_structure == "spatial":
            downsampling_stages = spatial_downsampling_stages(
                resolved_image_shape,
                grid_shape,
            )
            expected_channels = downsampling_stages + 1
            default_channels = tuple(
                reversed(default_multiscale_channels(expected_channels))
            )
        else:
            downsampling_stages = None
            expected_channels = conv_layers + 1
            default_channels = (64,) + (32,) * conv_layers

        if conv_channels is None:
            resolved_conv_channels = default_channels
        else:
            if not isinstance(conv_channels, (tuple, list)):
                raise TypeError("conv_channels must be a sequence of positive integers.")
            resolved_conv_channels = tuple(conv_channels)
        if len(resolved_conv_channels) != expected_channels:
            raise ValueError(
                "conv_channels must contain one width per spatial scale for a "
                "spatial decoder, or the projection width plus one width per "
                "decoder block for a global decoder."
            )
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0
            for width in resolved_conv_channels
        ):
            raise ValueError("conv_channels must contain only positive integers.")

        self.architecture = "conv"
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim
        self.image_shape = resolved_image_shape
        self.grid_shape = grid_shape
        self.decoder_grid_shape = decoder_grid_shape
        self.spatial_grid_size = (
            grid_shape[0] if codebook_structure == "spatial" else None
        )
        self.num_latent_positions = grid_shape[0] * grid_shape[1]
        self.num_mixtures = num_mixtures
        self.num_parameter_channels = 10 * num_mixtures
        self.conv_layers = conv_layers
        self.conv_channels = resolved_conv_channels
        self.convs_per_scale = convs_per_scale
        self.conv_kernel_size = conv_kernel_size
        self.upsampling_mode = upsampling_mode
        self.num_spatial_upsampling_stages = downsampling_stages
        self.codebook_structure = codebook_structure
        self.shared_latent_enabled = shared_latent

        projection_channels = resolved_conv_channels[0]
        if codebook_structure == "spatial":
            self.spatial_pyramid = SpatialPyramidDecoder(
                latent_dim * (2 if shared_latent else 1),
                resolved_image_shape,
                grid_shape,
                resolved_conv_channels,
                convs_per_scale=convs_per_scale,
                kernel_size=conv_kernel_size,
                upsampling_mode=upsampling_mode,
                activation=activation,
                weight_init=weight_init,
                bias_init=bias_init,
                bias_value=bias_value,
                negative_slope=negative_slope,
            )
            output_layer = nn.Conv2d(
                resolved_conv_channels[-1],
                self.num_parameter_channels,
                kernel_size=conv_kernel_size,
                padding=conv_kernel_size // 2,
                bias=False,
            )
            initialize_conv2d_layer(
                output_layer,
                activation="identity",
                weight_init=output_weight_init,
                bias_init="zeros",
            )
            self.network = nn.Sequential(output_layer)
        else:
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
                self.num_parameter_channels,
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

        self.spatial_output_bias = nn.Parameter(
            torch.zeros(1, self.num_parameter_channels, *resolved_image_shape[1:])
        )
        if output_bias_init == "constant":
            nn.init.constant_(
                self.spatial_output_bias,
                float(output_bias_value),
            )

    @property
    def output_bias(self) -> torch.Tensor:
        """Return the trainable RGB mixture-parameter bias."""
        return self.spatial_output_bias

    def forward(
        self,
        z: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw mixture parameters with shape (B, 10*K, H, W)."""
        if (
            not isinstance(z, torch.Tensor)
            or z.ndim == 0
            or z.shape[-1] != self.latent_dim
        ):
            raise ValueError(f"Expected latent dimension {self.latent_dim}.")

        if self.codebook_structure == "spatial":
            if z.ndim != 3:
                raise ValueError(
                    "Spatial latents must have shape "
                    f"(batch_size, {self.num_latent_positions}, {self.latent_dim})."
                )
            expected_shape = (
                z.shape[0],
                self.num_latent_positions,
                self.latent_dim,
            )
            if z.shape != expected_shape:
                raise ValueError(
                    "Spatial latents must have shape "
                    f"(batch_size, {self.num_latent_positions}, {self.latent_dim})."
                )
            latent_map = z.reshape(
                z.shape[0],
                *self.grid_shape,
                self.latent_dim,
            )
            if self.shared_latent_enabled:
                expected_shared_shape = (
                    z.shape[0],
                    *self.grid_shape,
                    self.latent_dim,
                )
                if (
                    not isinstance(shared_latents, torch.Tensor)
                    or tuple(shared_latents.shape) != expected_shared_shape
                ):
                    received = (
                        tuple(shared_latents.shape)
                        if isinstance(shared_latents, torch.Tensor)
                        else None
                    )
                    raise ValueError(
                        "shared_latents must have shape "
                        f"{expected_shared_shape}; received {received}."
                    )
                latent_map = torch.cat((latent_map, shared_latents), dim=-1)
            elif shared_latents is not None:
                raise ValueError(
                    "shared_latents were supplied to a decoder without shared-latent support."
                )
            features = latent_map.permute(0, 3, 1, 2)
            features = self.spatial_pyramid(features)
        else:
            if z.ndim != 2:
                raise ValueError(
                    "Global latents must have shape (batch_size, latent_dim)."
                )
            features = self.projection_activation(self.projection(z))
            features = features.reshape(-1, self.conv_channels[0], *self.grid_shape)

        return self.network(features) + self.spatial_output_bias

    def distribution(
        self,
        z: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> DiscretizedLogisticMixture:
        """Construct p_theta(x | z,u) from the decoder's raw parameter maps."""
        return DiscretizedLogisticMixture.from_parameter_tensor(
            self(z, shared_latents),
            self.num_mixtures,
        )

    def log_prob(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the RGB log probability mass, returning shape (B,)."""
        if not isinstance(x, torch.Tensor):
            raise TypeError("Observations must be a tensor.")
        parameters = self(z, shared_latents)
        batch_size = parameters.shape[0]
        if x.ndim == 2:
            expected_shape = (batch_size, self.observation_dim)
            if x.shape != expected_shape:
                raise ValueError(
                    f"Expected flattened observation shape {expected_shape}; "
                    f"received {tuple(x.shape)}."
                )
            image = x.reshape(batch_size, *self.image_shape)
        elif x.ndim == 4:
            expected_shape = (batch_size, *self.image_shape)
            if x.shape != expected_shape:
                raise ValueError(
                    f"Expected image observation shape {expected_shape}; "
                    f"received {tuple(x.shape)}."
                )
            image = x
        else:
            raise ValueError(
                "Observations must have shape (batch, observation_dim) "
                "or (batch, channels, height, width)."
            )

        distribution = DiscretizedLogisticMixture.from_parameter_tensor(
            parameters,
            self.num_mixtures,
        )
        return distribution.log_prob(image)

    def sample(
        self,
        z: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw quantized RGB observations in flattened channel-first layout."""
        samples = self.distribution(z, shared_latents).sample(generator=generator)
        return samples.reshape(samples.shape[0], self.observation_dim)

    @torch.no_grad()
    def initialize_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
        output_weight_std: float = 1e-3,
    ) -> None:
        """Initialize mixture means to empirical RGB means in [-1, 1]."""
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or not 0.0 < epsilon < 0.5
        ):
            raise ValueError("epsilon must be finite and between 0 and 0.5.")
        if (
            isinstance(output_weight_std, bool)
            or not isinstance(output_weight_std, (int, float))
            or not math.isfinite(output_weight_std)
            or output_weight_std <= 0.0
        ):
            raise ValueError("output_weight_std must be finite and positive.")

        pixel_means = torch.as_tensor(
            pixel_means,
            dtype=self.output_bias.dtype,
            device=self.output_bias.device,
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
        if not isinstance(output_layer, (nn.Conv2d, nn.ConvTranspose2d)):
            raise RuntimeError(
                "The convolutional decoder output layer must be a convolution."
            )

        output_layer.weight.normal_(mean=0.0, std=output_weight_std)
        self.output_bias.zero_()
        self._copy_mean_parameters(pixel_means, epsilon=epsilon)

    @torch.no_grad()
    def initialize_output_bias_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
    ) -> None:
        """Initialize only the RGB mixture means, preserving output weights."""
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not math.isfinite(epsilon)
            or not 0.0 < epsilon < 0.5
        ):
            raise ValueError("epsilon must be finite and in (0, 0.5).")
        pixel_means = torch.as_tensor(
            pixel_means,
            dtype=self.output_bias.dtype,
            device=self.output_bias.device,
        )
        if pixel_means.shape != (self.observation_dim,):
            raise ValueError(
                f"Expected pixel means with shape ({self.observation_dim},)."
            )
        if not torch.isfinite(pixel_means).all():
            raise ValueError("pixel_means must contain only finite values.")
        if torch.any((pixel_means < 0.0) | (pixel_means > 1.0)):
            raise ValueError("pixel_means must lie in [0, 1].")

        self._copy_mean_parameters(pixel_means, epsilon=epsilon)

    @torch.no_grad()
    def _copy_mean_parameters(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float,
    ) -> None:
        means = pixel_means.reshape(1, *self.image_shape)
        means = 2.0 * means.clamp(epsilon, 1.0 - epsilon) - 1.0
        start = self.num_mixtures
        stop = 4 * self.num_mixtures
        parameter_means = self.output_bias[:, start:stop].reshape(
            1,
            3,
            self.num_mixtures,
            *self.image_shape[1:],
        )
        parameter_means.copy_(
            means.unsqueeze(2).expand(-1, -1, self.num_mixtures, -1, -1)
        )
