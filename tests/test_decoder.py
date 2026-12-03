
import pytest
import torch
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
