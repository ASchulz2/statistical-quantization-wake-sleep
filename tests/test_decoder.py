
import pytest
import torch
from torch import nn
from torch.distributions import Bernoulli

from statistical_wake_sleep.models.decoder import BernoulliDecoder


def test_decoder_output_shape():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=784)
    z = torch.randn(16, 2)

    logits = decoder(z)

    assert logits.shape == (16, 784)


def test_decoder_supports_single_latent_vector():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=784)
    z = torch.randn(2)

    logits = decoder(z)

    assert logits.shape == (784,)


def test_decoder_log_prob_matches_distribution():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=10)
    z = torch.randn(8, 2)
    x = torch.bernoulli(torch.full((8, 10), 0.5))

    actual = decoder.log_prob(x, z)
    expected = Bernoulli(logits=decoder(z)).log_prob(x).sum(dim=-1)

    assert actual.shape == (8,)
    assert torch.allclose(actual, expected)


def test_decoder_sample_has_correct_shape_and_values():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=10)
    z = torch.randn(8, 2)

    samples = decoder.sample(z)

    assert samples.shape == (8, 10)
    assert torch.all((samples == 0) | (samples == 1))


def test_decoder_supports_gradients():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=10)
    z = torch.randn(8, 2)

    loss = -decoder(z).square().mean()
    loss.backward()

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in decoder.parameters()
    )


def test_decoder_rejects_wrong_latent_dimension():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=10)

    with pytest.raises(ValueError, match="Expected latent dimension"):
        decoder(torch.randn(8, 3))


def test_decoder_rejects_mismatched_observation_shape():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=10)

    with pytest.raises(ValueError, match="Expected observation shape"):
        decoder.log_prob(torch.randn(8, 12), torch.randn(8, 2))


def test_decoder_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        BernoulliDecoder(latent_dim=0)

    with pytest.raises(ValueError):
        BernoulliDecoder(latent_dim=2, hidden_dims=())

def test_decoder_initialization_uses_pixel_frequency_logits():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=4,
        hidden_dims=(8,),
    )
    pixel_means = torch.tensor([0.0, 0.25, 0.75, 1.0])

    decoder.initialize_from_pixel_means(pixel_means)

    expected_bias = torch.logit(pixel_means.clamp(1e-4, 1.0 - 1e-4))

    torch.testing.assert_close(
        decoder.network[-1].bias,
        expected_bias,
    )

def test_decoder_initialization_keeps_small_nonzero_output_weights():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=4,
        hidden_dims=(8,),
    )

    decoder.initialize_from_pixel_means(torch.full((4,), 0.5))

    output_weights = decoder.network[-1].weight

    assert torch.isfinite(output_weights).all()
    assert torch.count_nonzero(output_weights) > 0
    assert output_weights.std().item() < 0.01

def test_decoder_initialization_rejects_invalid_pixel_means():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=4,
        hidden_dims=(8,),
    )

    with pytest.raises(ValueError, match="shape"):
        decoder.initialize_from_pixel_means(torch.zeros(3))

    with pytest.raises(ValueError, match="finite"):
        decoder.initialize_from_pixel_means(
            torch.tensor([0.1, 0.2, float("nan"), 0.4])
        )

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        decoder.initialize_from_pixel_means(
            torch.tensor([0.1, 0.2, -0.1, 0.4])
        )

def test_decoder_initialization_rejects_invalid_parameters():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=4,
        hidden_dims=(8,),
    )
    pixel_means = torch.full((4,), 0.5)

    with pytest.raises(ValueError, match="epsilon"):
        decoder.initialize_from_pixel_means(pixel_means, epsilon=0.5)

    with pytest.raises(ValueError, match="output_weight_std"):
        decoder.initialize_from_pixel_means(
            pixel_means,
            output_weight_std=0.0,
        )

def test_initialize_output_bias_from_pixel_means_preserves_weights():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=4)

    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in decoder.named_parameters()
    }

    pixel_means = torch.tensor([0.0, 0.25, 0.5, 0.75])
    epsilon = 1e-4

    decoder.initialize_output_bias_from_pixel_means(
        pixel_means,
        epsilon=epsilon,
    )

    expected_bias = torch.logit(
        pixel_means.clamp(epsilon, 1.0 - epsilon)
    )

    assert torch.allclose(
        decoder.network[-1].bias,
        expected_bias,
    )

    for name, parameter in decoder.named_parameters():
        if name == "network.4.bias":
            continue

        assert torch.equal(parameter, original_parameters[name])


def test_initialize_output_bias_rejects_invalid_pixel_means():
    decoder = BernoulliDecoder(latent_dim=2, observation_dim=4)

    with pytest.raises(ValueError, match="one-dimensional"):
        decoder.initialize_output_bias_from_pixel_means(
            torch.zeros(2, 2)
        )

    with pytest.raises(ValueError, match="match the decoder output"):
        decoder.initialize_output_bias_from_pixel_means(
            torch.zeros(3)
        )

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        decoder.initialize_output_bias_from_pixel_means(
            torch.tensor([0.0, 0.25, 0.5, 1.5])
        )


def test_configurable_decoder_initialization():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=12,
        hidden_dims=(16, 8),
        activation="gelu",
        weight_init="xavier_normal",
        bias_init="zeros",
        output_weight_init="orthogonal",
        output_bias_init="constant",
        output_bias_value=0.15,
    )

    assert isinstance(decoder.network[1], nn.GELU)
    assert isinstance(decoder.network[3], nn.GELU)

    hidden_linears = [
        decoder.network[0],
        decoder.network[2],
    ]

    for layer in hidden_linears:
        assert isinstance(layer, nn.Linear)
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

    assert decoder(torch.randn(5, 2)).shape == (5, 12)