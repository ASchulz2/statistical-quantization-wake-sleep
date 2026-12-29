from __future__ import annotations

import pytest
import torch
from torch import nn

from statistical_wake_sleep.models import (
    DiscretizedLogisticMixtureDecoder,
    PixelCNNCategoricalPrior,
    RecognitionModel,
    WakeSleepModel,
)
from statistical_wake_sleep.models.decoder import BernoulliDecoder


def test_rgb_spatial_recognition_uses_an_eight_by_eight_feature_map():
    model = RecognitionModel(
        observation_dim=3 * 32 * 32,
        num_components=64,
        latent_dim=3,
        hidden_dims=(32, 16),
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
    )
    observations = torch.rand(2, 3 * 32 * 32)

    logits, means, variances = model(observations)

    encoder_convolutions = [
        layer for layer in model.encoder.modules() if isinstance(layer, nn.Conv2d)
    ]
    assert encoder_convolutions[0].in_channels == 3
    assert model.encoder.num_downsampling_stages == 2
    assert model.encoder.scale_shapes == ((32, 32), (16, 16), (8, 8))
    assert model.spatial_shape == (8, 8)
    assert model.num_latent_positions == 64
    assert logits.shape == (2, 64, 64)
    assert means.shape == (2, 64, 64, 3)
    assert variances.shape == (2, 64, 64, 3)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(means).all()
    assert torch.isfinite(variances).all()

    (logits.square().mean() + means.square().mean() + variances.mean()).backward()
    assert all(layer.weight.grad is not None for layer in encoder_convolutions)
    assert torch.isfinite(encoder_convolutions[0].weight.grad).all()


def test_rgb_spatial_recognition_configures_convolutions_per_scale():
    model = RecognitionModel(
        observation_dim=3 * 32 * 32,
        num_components=64,
        latent_dim=2,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        convs_per_scale=2,
    )

    logits, means, variances = model(torch.rand(2, 3 * 32 * 32))
    encoder_convolutions = [
        layer
        for layer in model.encoder.modules()
        if isinstance(layer, nn.Conv2d)
    ]

    assert len(encoder_convolutions) == 6
    assert [layer.out_channels for layer in encoder_convolutions] == [
        32, 32, 64, 64, 128, 128
    ]
    assert logits.shape == (2, 64, 64)
    assert means.shape == (2, 64, 64, 2)
    assert variances.shape == (2, 64, 64, 2)


def test_rgb_convolutional_decoder_maps_64_latents_to_flattened_rgb():
    decoder = BernoulliDecoder(
        latent_dim=3,
        observation_dim=3 * 32 * 32,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
    )
    latent_vectors = torch.randn(2, 64, 3)

    logits = decoder(latent_vectors)
    observations = torch.randint(0, 2, (2, 3 * 32 * 32)).float()
    log_prob = decoder.log_prob(observations, latent_vectors)
    samples = decoder.sample(latent_vectors)

    assert decoder.grid_shape == (8, 8)
    assert decoder.num_latent_positions == 64
    assert decoder.spatial_output_bias.shape == (1, 3, 32, 32)
    assert logits.shape == (2, 3 * 32 * 32)
    assert log_prob.shape == (2,)
    assert samples.shape == (2, 3 * 32 * 32)
    assert torch.isfinite(log_prob).all()
    assert torch.all((samples == 0) | (samples == 1))

    (-log_prob.mean()).backward()
    assert decoder.spatial_pyramid.projection.weight.grad is not None
    assert torch.isfinite(decoder.spatial_pyramid.projection.weight.grad).all()


def test_discretized_logistic_decoder_uses_rgb_parameter_maps_and_log_prob():
    decoder = DiscretizedLogisticMixtureDecoder(
        latent_dim=3,
        observation_dim=3 * 32 * 32,
        image_shape=(3, 32, 32),
        num_mixtures=4,
        codebook_structure="spatial",
        conv_layers=3,
    )
    latent_vectors = torch.randn(2, 64, 3, requires_grad=True)
    observations = torch.rand(2, 3 * 32 * 32) * 2.0 - 1.0

    parameters = decoder(latent_vectors)
    log_prob = decoder.log_prob(observations, latent_vectors)
    samples = decoder.sample(
        latent_vectors,
        generator=torch.Generator().manual_seed(800),
    )

    assert parameters.shape == (2, 40, 32, 32)
    decoder_convolutions = [
        layer
        for module in (decoder.spatial_pyramid, decoder.network)
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    assert decoder.spatial_pyramid.num_upsampling_stages == 2
    assert len(decoder_convolutions) == 4
    assert log_prob.shape == (2,)
    assert torch.isfinite(log_prob).all()
    assert samples.shape == (2, 3 * 32 * 32)
    assert torch.all(samples >= -1.0)
    assert torch.all(samples <= 1.0)

    (-log_prob.mean()).backward()
    assert latent_vectors.grad is not None
    assert torch.isfinite(latent_vectors.grad).all()
    assert decoder.spatial_pyramid.projection.weight.grad is not None
    assert torch.isfinite(decoder.spatial_pyramid.projection.weight.grad).all()


def test_rgb_logistic_model_supports_wake_and_sleep_objectives():
    from statistical_wake_sleep.objectives import (
        sleep_objective_terms,
        wake_objective_terms,
    )

    model = WakeSleepModel(
        num_components=64,
        latent_dim=3,
        observation_dim=3 * 32 * 32,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        recognition_conv_channels=(32, 64, 3),
        decoder_conv_channels=(3, 64, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=2,
    )
    observations = torch.rand(2, 3 * 32 * 32) * 2.0 - 1.0
    wake_terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(803),
        codebook_estimator="analytic",
    )
    assert torch.isfinite(wake_terms.total)
    wake_terms.total.backward()
    assert model.generative.decoder.network[-1].weight.grad is not None
    assert torch.isfinite(model.generative.decoder.network[-1].weight.grad).all()

    model.zero_grad(set_to_none=True)
    sleep_terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(804),
    )
    assert torch.isfinite(sleep_terms.total)
    sleep_terms.total.backward()
    assert model.recognition.component_head.weight.grad is not None
    assert torch.isfinite(model.recognition.component_head.weight.grad).all()


def test_pixelcnn_prior_supports_an_eight_by_eight_component_map():
    prior = PixelCNNCategoricalPrior(
        num_components=64,
        hidden_channels=8,
        num_layers=6,
        grid_shape=(8, 8),
    )
    component_maps = torch.randint(0, 64, (2, 8, 8))

    logits = prior(component_maps)
    log_prob = prior.log_prob(component_maps)
    samples = prior.sample(
        3,
        generator=torch.Generator().manual_seed(801),
    )

    assert prior.num_positions == 64
    assert logits.shape == (2, 64, 64)
    assert log_prob.shape == (2,)
    assert torch.isfinite(log_prob).all()
    assert samples.shape == (3, 64)
    assert torch.all((samples >= 0) & (samples < 64))


def test_wake_sleep_model_integrates_rgb_spatial_geometry_and_pixelcnn():
    model = WakeSleepModel(
        num_components=64,
        latent_dim=3,
        observation_dim=3 * 32 * 32,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        recognition_conv_channels=(32, 64, 3),
        decoder_conv_channels=(3, 64, 32),
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=6,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=3,
    )

    indices, latent_vectors, observations = model.sample_prior(
        1,
        generator=torch.Generator().manual_seed(802),
    )
    log_prior, log_codebook, log_observation = model.log_joint_terms(
        observations,
        latent_vectors,
        indices,
    )

    assert model.image_shape == (3, 32, 32)
    assert model.num_latent_positions == 64
    assert indices.shape == (1, 64)
    assert latent_vectors.shape == (1, 64, 3)
    assert observations.shape == (1, 3 * 32 * 32)
    assert log_prior.shape == (1,)
    assert log_codebook.shape == (1,)
    assert log_observation.shape == (1,)
    assert all(
        torch.isfinite(term).all()
        for term in (log_prior, log_codebook, log_observation)
    )


@pytest.mark.parametrize(
    ("image_shape", "observation_dim", "message"),
    [
        ((3, 32, 32), 784, "contains 3072 values"),
        ((3, 32, 30), 2880, "divisible by four"),
        ((3, 32), 96, "three positive integers"),
    ],
)
def test_convolutional_image_geometry_is_validated(
    image_shape,
    observation_dim,
    message,
):
    with pytest.raises(ValueError, match=message):
        RecognitionModel(
            observation_dim=observation_dim,
            architecture="conv",
            image_shape=image_shape,
        )
