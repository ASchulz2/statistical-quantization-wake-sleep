import pytest
import torch

from statistical_wake_sleep.models.image_geometry import (
    spatial_downsampling_stages,
)
from statistical_wake_sleep.models.multiscale import (
    SpatialPyramidDecoder,
    SpatialPyramidEncoder,
    default_multiscale_channels,
)


@pytest.mark.parametrize(
    ("image_shape", "grid_shape", "expected_stages"),
    [
        ((3, 32, 32), (4, 4), 3),
        ((3, 32, 32), (8, 8), 2),
        ((3, 32, 32), (5, 5), 3),
        ((1, 28, 28), (7, 7), 2),
        ((1, 28, 28), (14, 14), 1),
    ],
)
def test_spatial_downsampling_depth_is_derived_from_image_and_grid(
    image_shape,
    grid_shape,
    expected_stages,
):
    assert spatial_downsampling_stages(image_shape, grid_shape) == expected_stages


@pytest.mark.parametrize(
    ("image_shape", "grid_shape"),
    [
        ((3, 32, 32), (4, 8)),
        ((3, 32, 32), (33, 33)),
    ],
)
def test_spatial_pyramid_rejects_non_mirrored_image_grid_geometry(
    image_shape,
    grid_shape,
):
    with pytest.raises(ValueError):
        spatial_downsampling_stages(image_shape, grid_shape)


def test_non_power_of_two_grid_uses_an_exact_final_scale_transition():
    encoder = SpatialPyramidEncoder(
        image_shape=(3, 32, 32),
        grid_shape=(5, 5),
        channels=(16, 24, 32, 48),
    )
    decoder = SpatialPyramidDecoder(
        latent_dim=2,
        image_shape=(3, 32, 32),
        grid_shape=(5, 5),
        channels=(48, 32, 24, 16),
    )

    assert encoder.scale_shapes == ((32, 32), (16, 16), (8, 8), (5, 5))
    assert decoder.scale_shapes == encoder.scale_shapes
    images = torch.randn(2, 3, 32, 32)
    latent_features = encoder(images)
    assert latent_features.shape == (2, 48, 5, 5)

    generated_features = decoder(torch.randn(2, 2, 5, 5))
    assert generated_features.shape == (2, 16, 32, 32)


def test_default_multiscale_channels_grow_and_saturate():
    assert default_multiscale_channels(4) == (32, 64, 128, 128)
    assert default_multiscale_channels(
        5,
        base_channels=16,
        maximum_channels=64,
    ) == (16, 32, 64, 64, 64)


@pytest.mark.parametrize("downsampling_mode", ["strided_conv", "max_pool"])
def test_spatial_pyramid_encoder_terminates_at_latent_grid(
    downsampling_mode,
):
    encoder = SpatialPyramidEncoder(
        image_shape=(3, 32, 32),
        grid_shape=(4, 4),
        channels=(16, 24, 32, 48),
        convs_per_scale=2,
        kernel_size=5,
        downsampling_mode=downsampling_mode,
        activation="tanh",
    )
    images = torch.randn(2, 3, 32, 32)
    features = encoder(images)

    assert encoder.num_downsampling_stages == 3
    assert len(encoder.stages) == 4
    assert features.shape == (2, 48, 4, 4)
    assert all(
        module.kernel_size == (5, 5)
        for module in encoder.modules()
        if isinstance(module, torch.nn.Conv2d)
    )
    features.square().mean().backward()
    assert all(
        parameter.grad is not None
        for parameter in encoder.parameters()
    )


@pytest.mark.parametrize("upsampling_mode", ["nearest", "bilinear"])
def test_spatial_pyramid_decoder_starts_at_latent_grid_and_reaches_image(
    upsampling_mode,
):
    decoder = SpatialPyramidDecoder(
        latent_dim=2,
        image_shape=(3, 32, 32),
        grid_shape=(4, 4),
        channels=(48, 32, 24, 16),
        convs_per_scale=2,
        kernel_size=3,
        upsampling_mode=upsampling_mode,
        activation="tanh",
    )
    latent_map = torch.randn(2, 2, 4, 4, requires_grad=True)
    features = decoder(latent_map)

    assert decoder.num_upsampling_stages == 3
    assert len(decoder.upsampling_blocks) == 3
    assert features.shape == (2, 16, 32, 32)
    features.square().mean().backward()
    assert latent_map.grad is not None
    assert all(
        parameter.grad is not None
        for parameter in decoder.parameters()
    )


def test_spatial_pyramids_reject_channel_schedules_with_wrong_scale_count():
    with pytest.raises(ValueError, match="one width per spatial scale"):
        SpatialPyramidEncoder(
            image_shape=(3, 32, 32),
            grid_shape=(4, 4),
            channels=(16, 32, 64),
        )

    with pytest.raises(ValueError, match="one width per spatial scale"):
        SpatialPyramidDecoder(
            latent_dim=2,
            image_shape=(3, 32, 32),
            grid_shape=(4, 4),
            channels=(64, 32, 16),
        )
