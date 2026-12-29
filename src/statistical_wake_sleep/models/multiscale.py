"""Non-residual multiscale convolutional blocks for spatial Wake-Sleep models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .image_geometry import (
    ImageShape,
    spatial_downsampling_stages,
    spatial_pyramid_shapes,
)
from .networks import (
    ActivationName,
    BiasInitName,
    WeightInitName,
    create_activation,
    initialize_conv2d_layer,
)


def default_multiscale_channels(
    num_scales: int,
    *,
    base_channels: int = 32,
    maximum_channels: int = 128,
) -> tuple[int, ...]:
    """Return a compact increasing channel schedule for a spatial pyramid."""
    for name, value in (
        ("num_scales", num_scales),
        ("base_channels", base_channels),
        ("maximum_channels", maximum_channels),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if base_channels > maximum_channels:
        raise ValueError("base_channels cannot exceed maximum_channels.")
    return tuple(
        min(base_channels * (2**index), maximum_channels)
        for index in range(num_scales)
    )


def _validate_kernel_size(kernel_size: int) -> None:
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, int)
        or kernel_size <= 0
        or kernel_size % 2 == 0
    ):
        raise ValueError("kernel_size must be a positive odd integer.")


def _validate_channels(channels: Sequence[int]) -> tuple[int, ...]:
    resolved = tuple(channels)
    if not resolved or any(
        isinstance(width, bool) or not isinstance(width, int) or width <= 0
        for width in resolved
    ):
        raise ValueError("channels must contain positive integers.")
    return resolved


class ConvScaleBlock(nn.Module):
    """A plain stack of convolutions at one spatial scale; no residual path."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_convolutions: int,
        kernel_size: int,
        first_stride: int = 1,
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if num_convolutions < 0:
            raise ValueError("num_convolutions must be nonnegative.")
        _validate_kernel_size(kernel_size)
        if first_stride not in {1, 2}:
            raise ValueError("first_stride must be one or two.")

        padding = kernel_size // 2
        layers: list[nn.Module] = []
        current_channels = in_channels
        for index in range(num_convolutions):
            convolution = nn.Conv2d(
                current_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=first_stride if index == 0 else 1,
                padding=padding,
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
            current_channels = out_channels
        self.layers = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class SpatialPyramidEncoder(nn.Module):
    """Encode an image down to the exact spatial latent-grid resolution.

    The first scale operates at image resolution. Intermediate scales halve
    both spatial dimensions; the final transition targets the requested grid
    exactly, including for non-power-of-two grid sizes. The number of
    transitions is derived from image and latent-grid geometry.
    """

    def __init__(
        self,
        image_shape: ImageShape,
        grid_shape: tuple[int, int],
        channels: Sequence[int],
        *,
        convs_per_scale: int = 1,
        kernel_size: int = 3,
        downsampling_mode: str = "strided_conv",
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if (
            isinstance(convs_per_scale, bool)
            or not isinstance(convs_per_scale, int)
            or convs_per_scale <= 0
        ):
            raise ValueError("convs_per_scale must be a positive integer.")
        if downsampling_mode not in {"strided_conv", "max_pool"}:
            raise ValueError(
                "downsampling_mode must be 'strided_conv' or 'max_pool'."
            )
        _validate_kernel_size(kernel_size)

        self.image_shape = image_shape
        self.grid_shape = grid_shape
        self.scale_shapes = spatial_pyramid_shapes(image_shape, grid_shape)
        self.num_downsampling_stages = spatial_downsampling_stages(
            image_shape,
            grid_shape,
        )
        self.channels = _validate_channels(channels)
        expected_scales = self.num_downsampling_stages + 1
        if len(self.channels) != expected_scales:
            raise ValueError(
                "Encoder channels must contain one width per spatial scale "
                f"({expected_scales} for image shape {image_shape} and "
                f"latent grid {grid_shape})."
            )

        self.convs_per_scale = convs_per_scale
        self.kernel_size = kernel_size
        self.downsampling_mode = downsampling_mode

        stages: list[nn.Module] = []
        in_channels = image_shape[0]
        for scale_index, out_channels in enumerate(self.channels):
            if scale_index == 0:
                downsampler: nn.Module = nn.Identity()
                first_stride = 1
            else:
                previous_shape = self.scale_shapes[scale_index - 1]
                target_shape = self.scale_shapes[scale_index]
                is_exact_halving = target_shape == (
                    previous_shape[0] // 2,
                    previous_shape[1] // 2,
                )
                if is_exact_halving and downsampling_mode == "max_pool":
                    downsampler = nn.MaxPool2d(kernel_size=2, stride=2)
                    first_stride = 1
                elif is_exact_halving:
                    downsampler = nn.Identity()
                    first_stride = 2
                elif downsampling_mode == "max_pool":
                    downsampler = nn.AdaptiveMaxPool2d(target_shape)
                    first_stride = 1
                else:
                    downsampler = nn.AdaptiveAvgPool2d(target_shape)
                    first_stride = 1

            block = ConvScaleBlock(
                in_channels,
                out_channels,
                num_convolutions=convs_per_scale,
                kernel_size=kernel_size,
                first_stride=first_stride,
                activation=activation,
                weight_init=weight_init,
                bias_init=bias_init,
                bias_value=bias_value,
                negative_slope=negative_slope,
            )
            stages.append(nn.Sequential(downsampler, block))
            in_channels = out_channels

        self.stages = nn.ModuleList(stages)
        self.output_channels = self.channels[-1]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != self.image_shape:
            raise ValueError(
                f"Expected images with shape (batch, {self.image_shape}); "
                f"received {tuple(images.shape)}."
            )
        features = images
        for stage in self.stages:
            features = stage(features)
        if tuple(features.shape[-2:]) != self.grid_shape:
            raise RuntimeError(
                "Recognition pyramid did not terminate at the latent grid: "
                f"expected {self.grid_shape}, received {tuple(features.shape[-2:])}."
            )
        return features


class SpatialUpsamplingBlock(nn.Module):
    """Resize to the next pyramid scale, then convolve without residuals."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        convs_per_scale: int,
        kernel_size: int,
        target_shape: tuple[int, int],
        upsampling_mode: str,
        activation: ActivationName,
        weight_init: WeightInitName,
        bias_init: BiasInitName,
        bias_value: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        if upsampling_mode not in {"nearest", "bilinear"}:
            raise ValueError("upsampling_mode must be 'nearest' or 'bilinear'.")
        self.upsampling_mode = upsampling_mode
        self.target_shape = target_shape
        self.convolutions = ConvScaleBlock(
            in_channels,
            out_channels,
            num_convolutions=convs_per_scale,
            kernel_size=kernel_size,
            activation=activation,
            weight_init=weight_init,
            bias_init=bias_init,
            bias_value=bias_value,
            negative_slope=negative_slope,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        interpolation_options = (
            {"align_corners": False}
            if self.upsampling_mode == "bilinear"
            else {}
        )
        features = F.interpolate(
            features,
            size=self.target_shape,
            mode=self.upsampling_mode,
            **interpolation_options,
        )
        return self.convolutions(features)


class SpatialPyramidDecoder(nn.Module):
    """Map spatial latents from the grid bottleneck back to image resolution."""

    def __init__(
        self,
        latent_dim: int,
        image_shape: ImageShape,
        grid_shape: tuple[int, int],
        channels: Sequence[int],
        *,
        convs_per_scale: int = 1,
        kernel_size: int = 3,
        upsampling_mode: str = "nearest",
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if (
            isinstance(convs_per_scale, bool)
            or not isinstance(convs_per_scale, int)
            or convs_per_scale <= 0
        ):
            raise ValueError("convs_per_scale must be a positive integer.")
        _validate_kernel_size(kernel_size)
        if upsampling_mode not in {"nearest", "bilinear"}:
            raise ValueError("upsampling_mode must be 'nearest' or 'bilinear'.")

        self.image_shape = image_shape
        self.grid_shape = grid_shape
        self.scale_shapes = spatial_pyramid_shapes(image_shape, grid_shape)
        self.num_upsampling_stages = spatial_downsampling_stages(
            image_shape,
            grid_shape,
        )
        self.channels = _validate_channels(channels)
        expected_scales = self.num_upsampling_stages + 1
        if len(self.channels) != expected_scales:
            raise ValueError(
                "Decoder channels must contain one width per spatial scale "
                f"({expected_scales} for image shape {image_shape} and "
                f"latent grid {grid_shape})."
            )
        self.convs_per_scale = convs_per_scale
        self.kernel_size = kernel_size
        self.upsampling_mode = upsampling_mode

        padding = kernel_size // 2
        self.projection = nn.Conv2d(
            latent_dim,
            self.channels[0],
            kernel_size=kernel_size,
            padding=padding,
        )
        initialize_conv2d_layer(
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
        self.bottleneck_refinement = ConvScaleBlock(
            self.channels[0],
            self.channels[0],
            num_convolutions=convs_per_scale - 1,
            kernel_size=kernel_size,
            activation=activation,
            weight_init=weight_init,
            bias_init=bias_init,
            bias_value=bias_value,
            negative_slope=negative_slope,
        )

        self.upsampling_blocks = nn.ModuleList(
            [
                SpatialUpsamplingBlock(
                    self.channels[index],
                    self.channels[index + 1],
                    convs_per_scale=convs_per_scale,
                    kernel_size=kernel_size,
                    target_shape=self.scale_shapes[-2 - index],
                    upsampling_mode=upsampling_mode,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )
                for index in range(self.num_upsampling_stages)
            ]
        )

    def forward(self, latent_map: torch.Tensor) -> torch.Tensor:
        if (
            latent_map.ndim != 4
            or latent_map.shape[1] <= 0
            or tuple(latent_map.shape[-2:]) != self.grid_shape
        ):
            raise ValueError(
                "Latent feature map must have shape "
                f"(batch, channels, {self.grid_shape[0]}, {self.grid_shape[1]})."
            )
        features = self.projection_activation(self.projection(latent_map))
        features = self.bottleneck_refinement(features)
        for block in self.upsampling_blocks:
            features = block(features)
        if tuple(features.shape[-2:]) != self.image_shape[1:]:
            raise RuntimeError(
                "Generation pyramid did not reach image resolution: "
                f"expected {self.image_shape[1:]}, "
                f"received {tuple(features.shape[-2:])}."
            )
        return features
