import torch
from torch import nn

from statistical_wake_sleep.models.discretized_logistic_decoder import (
    DiscretizedLogisticMixtureDecoder,
)


def test_discretized_logistic_decoder_uses_spatial_upsampling_pyramid():
    decoder = DiscretizedLogisticMixtureDecoder(
        latent_dim=2,
        observation_dim=3 * 32 * 32,
        image_shape=(3, 32, 32),
        num_mixtures=1,
        codebook_structure="spatial",
        spatial_grid_size=4,
        conv_channels=(48, 40, 32, 24),
        convs_per_scale=2,
        conv_kernel_size=5,
        upsampling_mode="nearest",
    )
    assert decoder.spatial_pyramid.projection.out_channels == 48
    assert decoder.spatial_pyramid.num_upsampling_stages == 3
    assert len(decoder.spatial_pyramid.upsampling_blocks) == 3
    convolutions = [
        layer
        for module in (decoder.spatial_pyramid, decoder.network)
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    assert convolutions[-1].out_channels == 10
    assert all(layer.kernel_size == (5, 5) for layer in convolutions)

    parameters = decoder(torch.randn(2, 16, 2))
    assert parameters.shape == (2, 10, 32, 32)
    parameters.square().mean().backward()
    assert all(layer.weight.grad is not None for layer in convolutions)
