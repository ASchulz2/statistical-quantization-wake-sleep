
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

@pytest.mark.parametrize(
    "leading_shape",
    [(), (5,), (2, 3)],
)
def test_convolutional_decoder_supports_arbitrary_leading_dimensions(
    leading_shape,
):
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
    )
    z = torch.randn(*leading_shape, 2) if leading_shape else torch.randn(2)

    logits = decoder(z)

    assert logits.shape == (*leading_shape, 784)
    assert torch.isfinite(logits).all()


def test_convolutional_decoder_distribution_log_prob_and_sampling():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
    )
    z = torch.randn(4, 2)
    observations = torch.bernoulli(torch.full((4, 784), 0.5))

    logits = decoder(z)
    expected = Bernoulli(logits=logits).log_prob(observations).sum(dim=-1)
    actual = decoder.log_prob(observations, z)
    samples = decoder.sample(z)

    assert logits.shape == (4, 784)
    assert actual.shape == (4,)
    torch.testing.assert_close(actual, expected)
    assert samples.shape == (4, 784)
    assert torch.all((samples == 0) | (samples == 1))


def test_convolutional_decoder_supports_gradients():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
    )
    z = torch.randn(3, 2, requires_grad=True)

    decoder(z).square().mean().backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in decoder.parameters()
    )


def test_convolutional_decoder_initializes_per_pixel_output_bias():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
    )
    pixel_means = torch.linspace(0.05, 0.95, 784)

    decoder.initialize_from_pixel_means(pixel_means)

    expected_bias = torch.logit(pixel_means.clamp(1e-4, 1.0 - 1e-4))
    torch.testing.assert_close(decoder.output_bias.reshape(-1), expected_bias)

    output_weights = decoder.network[-1].weight
    assert torch.isfinite(output_weights).all()
    assert torch.count_nonzero(output_weights) > 0
    assert output_weights.std().item() < 0.01


def test_convolutional_output_bias_initialization_preserves_weights():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
    )
    original_parameters = {
        name: parameter.detach().clone()
        for name, parameter in decoder.named_parameters()
    }
    pixel_means = torch.linspace(0.1, 0.9, 784)

    decoder.initialize_output_bias_from_pixel_means(pixel_means)

    expected_bias = torch.logit(pixel_means.clamp(1e-4, 1.0 - 1e-4))
    torch.testing.assert_close(decoder.output_bias.reshape(-1), expected_bias)

    for name, parameter in decoder.named_parameters():
        if name != "spatial_output_bias":
            assert torch.equal(parameter, original_parameters[name])


def test_convolutional_decoder_rejects_non_mnist_observation_dimensions():
    with pytest.raises(ValueError, match="observation_dim=784"):
        BernoulliDecoder(
            latent_dim=2,
            observation_dim=100,
            architecture="conv",
        )



def test_convolutional_decoder_supports_configurable_initialization():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        activation="gelu",
        weight_init="xavier_normal",
        bias_init="zeros",
        output_weight_init="orthogonal",
        output_bias_init="constant",
        output_bias_value=0.15,
        architecture="conv",
    )

    assert isinstance(decoder.projection_activation, nn.GELU)
    assert isinstance(decoder.network[1], nn.GELU)
    torch.testing.assert_close(
        decoder.projection.bias,
        torch.zeros_like(decoder.projection.bias),
    )
    torch.testing.assert_close(
        decoder.network[0].bias,
        torch.zeros_like(decoder.network[0].bias),
    )
    torch.testing.assert_close(
        decoder.output_bias,
        torch.full_like(decoder.output_bias, 0.15),
    )
    assert decoder.network[-1].bias is None


def test_decoder_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unsupported decoder architecture"):
        BernoulliDecoder(
            latent_dim=2,
            observation_dim=784,
            architecture="residual",
        )



def test_convolutional_decoder_supports_configurable_hidden_depth():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=784,
        architecture="conv",
        conv_layers=3,
    )

    logits = decoder(torch.randn(4, 2))
    convolutional_layers = [
        layer
        for layer in decoder.network
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))
    ]

    assert decoder.conv_layers == 3
    assert len(convolutional_layers) == 4
    assert logits.shape == (4, 784)
    assert torch.isfinite(logits).all()


def test_default_mlp_decoder_preserves_legacy_state_dict_keys():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=4,
        hidden_dims=(8,),
    )

    assert decoder.architecture == "mlp"
    assert list(decoder.state_dict()) == [
        "network.0.weight",
        "network.0.bias",
        "network.2.weight",
        "network.2.bias",
    ]


def test_decoder_uses_configurable_non_residual_spatial_upsampling_pyramid():
    decoder = BernoulliDecoder(
        latent_dim=2,
        observation_dim=3 * 32 * 32,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        spatial_grid_size=4,
        conv_channels=(48, 40, 32, 24),
        convs_per_scale=2,
        conv_kernel_size=5,
        upsampling_mode="bilinear",
    )
    assert decoder.spatial_pyramid.projection.in_channels == 2
    assert decoder.spatial_pyramid.projection.out_channels == 48
    assert decoder.spatial_pyramid.num_upsampling_stages == 3
    assert len(decoder.spatial_pyramid.upsampling_blocks) == 3
    convolutions = [
        layer
        for module in (decoder.spatial_pyramid, decoder.network)
        for layer in module.modules()
        if isinstance(layer, nn.Conv2d)
    ]
    assert convolutions[-1].out_channels == 3
    assert all(layer.kernel_size == (5, 5) for layer in convolutions)
    latents = torch.randn(2, 16, 2)
    logits = decoder(latents)
    assert logits.shape == (2, 3 * 32 * 32)
    logits.square().mean().backward()
    assert all(layer.weight.grad is not None for layer in convolutions)


def test_decoder_rejects_invalid_spatial_pyramid_channel_schedules():
    common = {
        "latent_dim": 2,
        "observation_dim": 3 * 32 * 32,
        "architecture": "conv",
        "codebook_structure": "spatial",
        "image_shape": (3, 32, 32),
        "spatial_grid_size": 4,
    }
    with pytest.raises(ValueError, match="one width per spatial scale"):
        BernoulliDecoder(**common, conv_channels=(64, 32))
    with pytest.raises(ValueError, match="positive integers"):
        BernoulliDecoder(**common, conv_channels=(64, 48, 32, 0))
