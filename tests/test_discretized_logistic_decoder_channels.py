import torch
from torch import nn

from statistical_wake_sleep.models.discretized_logistic_decoder import (
    DiscretizedLogisticMixtureDecoder,
)


def test_discretized_logistic_decoder_uses_configurable_channel_schedule():
    decoder = DiscretizedLogisticMixtureDecoder(
        latent_dim=2,
        observation_dim=3 * 32 * 32,
        image_shape=(3, 32, 32),
        num_mixtures=1,
        codebook_structure="spatial",
        conv_layers=2,
        spatial_grid_size=4,
        conv_channels=(48, 24, 12),
    )
    assert decoder.spatial_projection.out_channels == 48
    convolutions = [
        layer for layer in decoder.network
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))
    ]
    assert [(layer.in_channels, layer.out_channels) for layer in convolutions] == [
        (48, 24), (24, 12), (12, 10)
    ]
    parameters = decoder(torch.randn(2, 16, 2))
    assert parameters.shape == (2, 10, 32, 32)
    parameters.square().mean().backward()
    assert all(layer.weight.grad is not None for layer in convolutions)
