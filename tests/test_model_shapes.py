import torch
from torch import nn

from statistical_wake_sleep.models import WakeSleepModel


def test_wake_sleep_model_forward_and_sampling_shapes():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(16, 8),
        recognition_hidden_dims=(16, 8),
    )

    observations = torch.bernoulli(torch.full((5, 12), 0.5))

    logits, means, variances = model.recognition(observations)

    assert logits.shape == (5, 4)
    assert means.shape == (5, 4, 2)
    assert variances.shape == (5, 4, 2)

    posterior_components, posterior_latents = (
        model.sample_posterior(observations)
    )

    assert posterior_components.shape == (5,)
    assert posterior_latents.shape == (5, 2)

    prior_components, prior_latents, generated = model.sample_prior(5)

    assert prior_components.shape == (5,)
    assert prior_latents.shape == (5, 2)
    assert generated.shape == (5, 12)

    log_joint = model.log_joint(
        observations,
        posterior_latents,
        posterior_components,
    )
    log_posterior = model.log_posterior(
        observations,
        posterior_latents,
        posterior_components,
    )

    assert log_joint.shape == (5,)
    assert log_posterior.shape == (5,)


def test_wake_sleep_model_forwards_independent_network_configurations():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(16, 8),
        recognition_hidden_dims=(16, 8),
        recognition_initial_variance=0.7,
        recognition_activation="leaky_relu",
        recognition_negative_slope=0.2,
        recognition_weight_init="kaiming_normal",
        recognition_bias_init="zeros",
        recognition_head_weight_init="xavier_uniform",
        recognition_head_bias_init="constant",
        recognition_head_bias_value=0.15,
        decoder_activation="gelu",
        decoder_weight_init="xavier_normal",
        decoder_bias_init="zeros",
        decoder_output_weight_init="orthogonal",
        decoder_output_bias_init="constant",
        decoder_output_bias_value=0.15,
    )

    recognition = model.recognition
    decoder = model.generative.decoder

    assert isinstance(recognition.encoder[1], nn.LeakyReLU)
    assert recognition.encoder[1].negative_slope == 0.2
    assert isinstance(recognition.encoder[3], nn.LeakyReLU)

    recognition_hidden_linears = [
        layer
        for layer in recognition.encoder
        if isinstance(layer, nn.Linear)
    ]

    assert len(recognition_hidden_linears) == 2

    for layer in recognition_hidden_linears:
        assert torch.isfinite(layer.weight).all()
        torch.testing.assert_close(
            layer.bias,
            torch.zeros_like(layer.bias),
        )

    for head in (recognition.component_head, recognition.mean_head):
        torch.testing.assert_close(
            head.bias,
            torch.full_like(head.bias, 0.15),
        )

    # The special variance-head initialization must remain intact.
    observations = torch.rand(5, 12)
    _, _, variances = recognition(observations)

    torch.testing.assert_close(
        variances,
        torch.full_like(variances, 0.7),
    )

    assert isinstance(decoder.network[1], nn.GELU)
    assert isinstance(decoder.network[3], nn.GELU)

    decoder_hidden_linears = [
        layer
        for layer in decoder.network
        if isinstance(layer, nn.Linear)
    ][:-1]

    assert len(decoder_hidden_linears) == 2

    for layer in decoder_hidden_linears:
        assert torch.isfinite(layer.weight).all()
        torch.testing.assert_close(
            layer.bias,
            torch.zeros_like(layer.bias),
        )

    output_layer = decoder.network[-1]

    assert isinstance(output_layer, nn.Linear)
    torch.testing.assert_close(
        output_layer.bias,
        torch.full_like(output_layer.bias, 0.15),
    )

    # Orthogonal initialization gives orthonormal columns here.
    identity = torch.eye(output_layer.in_features)
    torch.testing.assert_close(
        output_layer.weight.T @ output_layer.weight,
        identity,
        atol=1e-5,
        rtol=1e-5,
    )


def test_wake_sleep_model_supports_convolutional_recognition_with_mlp_decoder():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=784,
        decoder_hidden_dims=(16,),
        recognition_hidden_dims=(32,),
        recognition_architecture="conv",
    )

    observations = torch.rand(3, 784)
    logits, means, variances = model.recognition(observations)

    assert logits.shape == (3, 4)
    assert means.shape == (3, 4, 2)
    assert variances.shape == (3, 4, 2)
    assert isinstance(model.recognition.encoder[0], nn.Conv2d)

    components, latents = model.sample_posterior(observations)
    assert components.shape == (3,)
    assert latents.shape == (3, 2)

    prior_components, prior_latents, generated = model.sample_prior(3)
    assert prior_components.shape == (3,)
    assert prior_latents.shape == (3, 2)
    assert generated.shape == (3, 784)


def test_wake_sleep_model_supports_convolutional_decoder():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=784,
        decoder_architecture="conv",
        recognition_hidden_dims=(16, 8),
    )
    device = next(model.parameters()).device
    observations = torch.bernoulli(
        torch.full((5, 784), 0.5, device=device)
    )
    latents = torch.randn(5, 2, device=device)

    logits = model.generative.decoder(latents)
    log_prob = model.generative.decoder.log_prob(observations, latents)
    prior_components, prior_latents, generated = model.sample_prior(5)

    assert logits.shape == (5, 784)
    assert log_prob.shape == (5,)
    assert prior_components.shape == (5,)
    assert prior_latents.shape == (5, 2)
    assert generated.shape == (5, 784)

    model.generative.decoder(latents).square().mean().backward()
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.generative.decoder.parameters()
    )


def test_wake_sleep_model_supports_convolutional_recognition_and_decoder():
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=784,
        decoder_hidden_dims=(16,),
        recognition_hidden_dims=(32,),
        recognition_architecture="conv",
        decoder_architecture="conv",
    )

    device = next(model.parameters()).device
    observations = torch.bernoulli(
        torch.full((5, 784), 0.5, device=device)
    )

    logits, means, variances = model.recognition(observations)

    assert logits.shape == (5, 4)
    assert means.shape == (5, 4, 2)
    assert variances.shape == (5, 4, 2)
    assert isinstance(model.recognition.encoder[0], nn.Conv2d)

    components, latents = model.sample_posterior(observations)
    assert components.shape == (5,)
    assert latents.shape == (5, 2)

    decoder_logits = model.generative.decoder(latents)
    log_prob = model.generative.decoder.log_prob(observations, latents)
    assert decoder_logits.shape == (5, 784)
    assert log_prob.shape == (5,)

    prior_components, prior_latents, generated = model.sample_prior(5)
    assert prior_components.shape == (5,)
    assert prior_latents.shape == (5, 2)
    assert generated.shape == (5, 784)

    decoder_logits.square().mean().backward()
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.generative.decoder.parameters()
    )


def test_spatial_codebook_model_forward_sampling_and_joint_shapes():
    torch.manual_seed(17)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=2,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        recognition_conv_channels=(32, 64, 2),
        decoder_conv_channels=(16, 64, 32),
    )
    observations = torch.bernoulli(torch.full((3, 784), 0.5))

    logits, means, variances = model.recognition(observations)
    assert logits.shape == (3, 49, 49)
    assert means.shape == (3, 49, 49, 2)
    assert variances.shape == (3, 49, 49, 2)
    torch.testing.assert_close(
        torch.softmax(logits, dim=-1).sum(dim=-1),
        torch.ones(3, 49),
    )

    posterior_components, posterior_latents = model.sample_posterior(observations)
    assert posterior_components.shape == (3, 49)
    assert posterior_latents.shape == (3, 49, 2)

    prior_components, prior_latents, generated = model.sample_prior(3)
    assert prior_components.shape == (3, 49)
    assert prior_latents.shape == (3, 49, 2)
    assert generated.shape == (3, 784)

    assert model.log_joint(
        observations, posterior_latents, posterior_components
    ).shape == (3,)
    assert model.log_posterior(
        observations, posterior_latents, posterior_components
    ).shape == (3,)


def test_spatial_codebook_requires_matching_convolutional_architectures():
    import pytest

    from statistical_wake_sleep.experiment.config import ExperimentSettings

    with pytest.raises(ValueError, match="both convolutional"):
        ExperimentSettings(
            num_components=49,
            codebook_structure="spatial",
        )


def test_spatial_codebook_allows_independent_component_count_and_grid():
    from statistical_wake_sleep.experiment.config import ExperimentSettings

    settings = ExperimentSettings(
        num_components=32,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    assert settings.num_components == 32
    assert settings.spatial_grid_size == 7

    model = WakeSleepModel(
        num_components=32,
        latent_dim=2,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        recognition_conv_channels=(32, 64, 2),
        decoder_conv_channels=(2, 64, 32),
    )
    observations = torch.rand(3, 784)

    logits, means, variances = model.recognition(observations)
    components, latents, generated = model.sample_prior(3)

    assert model.num_components == 32
    assert model.num_latent_positions == 49
    assert logits.shape == (3, 49, 32)
    assert means.shape == (3, 49, 32, 2)
    assert variances.shape == (3, 49, 32, 2)
    assert components.shape == (3, 49)
    assert latents.shape == (3, 49, 2)
    assert generated.shape == (3, 784)
