"""Shared image geometry for convolutional observation models."""

from __future__ import annotations

from math import prod

type ImageShape = tuple[int, int, int]


def resolve_image_shape(
    image_shape: ImageShape | None,
    observation_dim: int,
) -> ImageShape:
    """Resolve and validate a channel-first image shape.

    Two stride-two convolutions and two stride-two transposed convolutions
    are used by the convolutional encoder/decoder. Consequently, both
    spatial dimensions must be divisible by four.
    """
    if image_shape is None:
        if observation_dim != 784:
            raise ValueError(
                "A non-default convolutional observation dimension requires "
                "an explicit image_shape; the default observation dimension "
                "784 (observation_dim=784) corresponds to (1, 28, 28)."
            )
        image_shape = (1, 28, 28)

    if (
        not isinstance(image_shape, tuple)
        or len(image_shape) != 3
        or any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
            for dimension in image_shape
        )
    ):
        raise ValueError(
            "image_shape must be a tuple of three positive integers "
            "(channels, height, width)."
        )

    if prod(image_shape) != observation_dim:
        raise ValueError(
            f"image_shape {image_shape} contains {prod(image_shape)} values, "
            f"but observation_dim is {observation_dim}."
        )

    _, height, width = image_shape
    if height % 4 != 0 or width % 4 != 0:
        raise ValueError(
            "Convolutional image height and width must both be divisible by four."
        )

    return image_shape


def spatial_grid_shape(image_shape: ImageShape) -> tuple[int, int]:
    """Return the feature-map shape after two stride-two convolutions."""
    return image_shape[1] // 4, image_shape[2] // 4


def resolve_spatial_grid_shape(
    image_shape: ImageShape,
    grid_size: int | None = None,
) -> tuple[int, int]:
    """Resolve a square latent grid independently of the image dimensions."""
    if grid_size is None:
        return spatial_grid_shape(image_shape)
    if (
        isinstance(grid_size, bool)
        or not isinstance(grid_size, int)
        or grid_size <= 0
    ):
        raise ValueError("spatial_grid_size must be a positive integer.")
    return grid_size, grid_size



def spatial_pyramid_shapes(
    image_shape: ImageShape,
    grid_shape: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    """Return image-to-latent spatial sizes for a mirrored pyramid.

    Intermediate scales halve both dimensions. If the requested latent grid
    is not reached by another exact halving, the final transition targets the
    grid directly. This supports arbitrary square grid sizes while ensuring
    the recognition bottleneck and generative starting map coincide exactly.
    """
    if (
        not isinstance(grid_shape, tuple)
        or len(grid_shape) != 2
        or any(
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
            for dimension in grid_shape
        )
    ):
        raise ValueError("grid_shape must contain two positive integers.")

    height, width = image_shape[1:]
    grid_height, grid_width = grid_shape
    if grid_height > height or grid_width > width:
        raise ValueError(
            f"Latent grid {grid_shape} cannot exceed image shape {(height, width)}."
        )
    if height * grid_width != width * grid_height:
        raise ValueError(
            "Image and latent-grid aspect ratios must match; "
            f"received image {(height, width)} and grid {grid_shape}."
        )

    shapes = [(height, width)]
    current_height, current_width = height, width
    while (current_height, current_width) != grid_shape:
        next_shape = (
            max(grid_height, current_height // 2),
            max(grid_width, current_width // 2),
        )
        if next_shape == (current_height, current_width):
            raise ValueError(
                f"Could not derive a decreasing pyramid from {(height, width)} "
                f"to latent grid {grid_shape}."
            )
        shapes.append(next_shape)
        current_height, current_width = next_shape

    return tuple(shapes)


def spatial_downsampling_stages(
    image_shape: ImageShape,
    grid_shape: tuple[int, int],
) -> int:
    """Return the number of transitions required to reach the latent grid."""
    return len(spatial_pyramid_shapes(image_shape, grid_shape)) - 1
