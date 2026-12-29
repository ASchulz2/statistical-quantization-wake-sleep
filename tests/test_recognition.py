import math

import pytest
import torch
from torch import nn

from statistical_wake_sleep.models import RecognitionModel


@pytest.fixture
def model() -> RecognitionModel:
    torch.manual_seed(42)
    return RecognitionModel(
        observation_dim=12,
        num_components=4,
        latent_dim=2,
        hidden_dims=(16, 8),
    )

@pytest.fixture
def batch() -> torch.Tensor:
    torch.manual_seed(123)
    return torch.rand(5, 12)

def test_forward_shapes(model, batch):
    logits, means, variances = model(batch)

    assert logits.shape == (5, 4)
    assert means.shape == (5, 4, 2)
    assert variances.shape == (5, 4, 2)

def test_single_observation_shapes(model):
    x = torch.rand(12)

    logits, means, variances = model(x)

    assert logits.shape == (4,)
    assert means.shape == (4, 2)
    assert variances.shape == (4, 2)

def test_component_probabilities_are_normalized(model, batch):
    probabilities = model.component_probs(batch)

    assert probabilities.shape == (5, 4)
    torch.testing.assert_close(
        probabilities.sum(dim=-1),
        torch.ones(5),
    )

def test_variances_are_positive_and_initialized_correctly(model, batch):
    _, _, variances = model(batch)

    assert torch.all(variances > model.variance_floor)
    torch.testing.assert_close(
        variances,
        torch.ones_like(variances),
    )

def test_categorical_log_prob_matches_log_softmax(model, batch):
    logits, _, _ = model(batch)
    indices = torch.tensor([0, 1, 2, 3, 1])

    actual = model.log_prob_component(batch, indices)
    expected = torch.log_softmax(logits, dim=-1).gather(
        -1,
        indices.unsqueeze(-1),
    ).squeeze(-1)

    torch.testing.assert_close(actual, expected)

def test_categorical_log_prob_supports_scalar_index(model, batch):
    actual = model.log_prob_component(batch, 2)

    assert actual.shape == (5,)

def test_sample_components_has_correct_shape_and_range(model, batch):
    indices = model.sample_components(batch)

    assert indices.shape == (5,)
    assert indices.dtype == torch.long
    assert torch.all((indices >= 0) & (indices < 4))

def test_sample_given_components_has_correct_shape(model, batch):
    indices = torch.tensor([0, 1, 2, 3, 1])

    latent = model.sample_given_components(batch, indices)

    assert latent.shape == (5, 2)

def test_sample_returns_expected_shapes(model, batch):
    indices, latent = model.sample(batch)

    assert indices.shape == (5,)
    assert latent.shape == (5, 2)

def test_sampling_is_reproducible_with_generator(model, batch):
    generator_a = torch.Generator().manual_seed(42)
    generator_b = torch.Generator().manual_seed(42)

    indices_a, latent_a = model.sample(batch, generator=generator_a)
    indices_b, latent_b = model.sample(batch, generator=generator_b)

    torch.testing.assert_close(indices_a, indices_b)
    torch.testing.assert_close(latent_a, latent_b)

def test_component_log_probs_match_diagonal_gaussian_formula(model, batch):
    _, means, variances = model(batch)
    latent = torch.randn(5, 2)

    actual = model.component_log_probs(batch, latent)

    difference = latent.unsqueeze(-2) - means
    expected = -0.5 * (
        math.log(2.0 * math.pi)
        + torch.log(variances)
        + difference.square() / variances
    ).sum(dim=-1)

    assert actual.shape == (5, 4)
    torch.testing.assert_close(actual, expected)

def test_selected_component_log_prob_matches_full_density(model, batch):
    indices = torch.tensor([0, 1, 2, 3, 1])
    latent = torch.randn(5, 2)

    all_log_probs = model.component_log_probs(batch, latent)
    selected = model.log_prob_given_component(batch, latent, indices)

    expected = all_log_probs.gather(
        -1,
        indices.unsqueeze(-1),
    ).squeeze(-1)

    torch.testing.assert_close(selected, expected)

def test_scalar_component_index_broadcasts(model, batch):
    latent = torch.randn(5, 2)

    selected = model.log_prob_given_component(batch, latent, 2)
    expected = model.component_log_probs(batch, latent)[:, 2]

    torch.testing.assert_close(selected, expected)

def test_reparameterized_sampling_supports_gradients(model, batch):
    indices = torch.tensor([0, 1, 2, 3, 1])

    latent = model.sample_given_components(batch, indices)
    loss = latent.square().mean()
    loss.backward()

    assert model.mean_head.weight.grad is not None
    assert model.raw_variance_head.weight.grad is not None
    assert torch.isfinite(model.mean_head.weight.grad).all()
    assert torch.isfinite(model.raw_variance_head.weight.grad).all()

def test_selected_component_density_only_updates_selected_head_outputs(
    model,
    batch,
):
    indices = torch.tensor([1, 1, 1, 1, 1])
    latent = torch.randn(5, 2)

    loss = -model.log_prob_given_component(batch, latent, indices).mean()
    loss.backward()

    mean_bias_grad = model.mean_head.bias.grad.reshape(4, 2)
    variance_bias_grad = model.raw_variance_head.bias.grad.reshape(4, 2)

    assert torch.count_nonzero(mean_bias_grad[1]) > 0
    assert torch.count_nonzero(variance_bias_grad[1]) > 0

    for component in (0, 2, 3):
        torch.testing.assert_close(
            mean_bias_grad[component],
            torch.zeros(2),
        )
        torch.testing.assert_close(
            variance_bias_grad[component],
            torch.zeros(2),
        )

def test_invalid_observation_dimension_is_rejected(model):
    with pytest.raises(ValueError, match="final dimension"):
        model(torch.rand(5, 10))

def test_invalid_latent_shape_is_rejected(model, batch):
    with pytest.raises(ValueError, match="Expected latent shape"):
        model.component_log_probs(batch, torch.rand(5, 3))

def test_out_of_range_component_is_rejected(model, batch):
    with pytest.raises(ValueError, match="out of range"):
        model.sample_given_components(batch, torch.full((5,), 4))

    with pytest.raises(ValueError, match="out of range"):
        model.log_prob_component(batch, 4)

def test_incompatible_component_indices_are_rejected(model, batch):
    with pytest.raises(ValueError, match="broadcastable"):
        model.sample_given_components(batch, torch.tensor([0, 1]))

    with pytest.raises(ValueError, match="broadcastable"):
        model.log_prob_component(batch, torch.tensor([0, 1]))

def test_invalid_dimensions_are_rejected():
    with pytest.raises(ValueError):
        RecognitionModel(observation_dim=0)

    with pytest.raises(ValueError):
        RecognitionModel(num_components=0)

    with pytest.raises(ValueError):
        RecognitionModel(latent_dim=0)

    with pytest.raises(ValueError):
        RecognitionModel(hidden_dims=())

    with pytest.raises(ValueError):
        RecognitionModel(variance_floor=0.0)

    with pytest.raises(ValueError):
        RecognitionModel(variance_floor=0.1, initial_variance=0.1)

def test_head_initialization_is_conservative(model, batch):
    model.initialize_heads(weight_std=1e-2)

    logits, means, variances = model(batch)

    # Categorical head starts close to uniform.
    probabilities = torch.softmax(logits, dim=-1)
    expected_probs = torch.full_like(probabilities, 1.0 / model.num_components)

    assert torch.allclose(
        probabilities,
        expected_probs,
        atol=1e-2,
        rtol=0.0,
    )

    # Gaussian means start close to zero.
    assert means.abs().max().item() < 0.1

    # Existing unit-variance initialization is preserved.
    torch.testing.assert_close(
        variances,
        torch.ones_like(variances),
    )

    # The heads have nonzero weights and zero biases.
    assert torch.count_nonzero(model.component_head.weight) > 0
    assert torch.count_nonzero(model.mean_head.weight) > 0

    torch.testing.assert_close(
        model.component_head.bias,
        torch.zeros_like(model.component_head.bias),
    )
    torch.testing.assert_close(
        model.mean_head.bias,
        torch.zeros_like(model.mean_head.bias),
    )

def test_head_initialization_rejects_invalid_weight_std(model):
    with pytest.raises(ValueError, match="weight_std"):
        model.initialize_heads(weight_std=0.0)

    with pytest.raises(ValueError, match="weight_std"):
        model.initialize_heads(weight_std=float("nan"))


def test_configurable_encoder_and_head_initialization():
    model = RecognitionModel(
        observation_dim=12,
        num_components=4,
        latent_dim=2,
        hidden_dims=(16, 8),
        initial_variance=0.7,
        activation="leaky_relu",
        negative_slope=0.2,
        weight_init="kaiming_normal",
        bias_init="zeros",
        head_weight_init="xavier_uniform",
        head_bias_init="constant",
        head_bias_value=0.15,
    )

    activations = [
        layer
        for layer in model.encoder
        if isinstance(layer, nn.LeakyReLU)
    ]

    assert len(activations) == 2
    assert all(layer.negative_slope == 0.2 for layer in activations)

    encoder_linears = [
        layer for layer in model.encoder if isinstance(layer, nn.Linear)
    ]

    for layer in encoder_linears:
        assert torch.isfinite(layer.weight).all()
        torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))

    for head in (model.component_head, model.mean_head):
        torch.testing.assert_close(
            head.bias,
            torch.full_like(head.bias, 0.15),
        )

    # The special variance-head initialization must remain intact.
    assert torch.count_nonzero(model.raw_variance_head.weight) == 0

    _, _, variances = model(torch.rand(5, 12))
    torch.testing.assert_close(
        variances,
        torch.full_like(variances, 0.7),
    )


def test_convolutional_encoder_preserves_posterior_shapes_and_leading_dims():
    torch.manual_seed(42)
    model = RecognitionModel(
        observation_dim=784,
        num_components=5,
        latent_dim=3,
        hidden_dims=(32, 16),
        architecture="conv",
    )

    observations = torch.rand(2, 3, 784)
    logits, means, variances = model(observations)

    assert isinstance(model.encoder[0], nn.Conv2d)
    assert logits.shape == (2, 3, 5)
    assert means.shape == (2, 3, 5, 3)
    assert variances.shape == (2, 3, 5, 3)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(means).all()
    assert torch.isfinite(variances).all()
    assert torch.all(variances > model.variance_floor)

    loss = logits.square().mean() + means.square().mean() + variances.mean()
    loss.backward()

    assert model.encoder[0].weight.grad is not None
    assert torch.isfinite(model.encoder[0].weight.grad).all()


def test_convolutional_encoder_supports_configurable_depth():
    model = RecognitionModel(
        observation_dim=784,
        num_components=5,
        latent_dim=2,
        hidden_dims=(16,),
        architecture="conv",
        conv_layers=4,
    )

    logits, means, variances = model(torch.rand(3, 784))
    convolutional_layers = [
        layer for layer in model.encoder if isinstance(layer, nn.Conv2d)
    ]

    assert model.conv_layers == 4
    assert len(convolutional_layers) == 4
    assert logits.shape == (3, 5)
    assert means.shape == (3, 5, 2)
    assert variances.shape == (3, 5, 2)


def test_convolutional_encoder_rejects_non_mnist_observation_dimension():
    with pytest.raises(ValueError, match="observation dimension 784"):
        RecognitionModel(
            observation_dim=12,
            num_components=4,
            latent_dim=2,
            hidden_dims=(16,),
            architecture="conv",
        )


def test_recognition_uses_configurable_non_residual_spatial_pyramid():
    model = RecognitionModel(
        observation_dim=3 * 32 * 32,
        num_components=5,
        latent_dim=2,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        spatial_grid_size=4,
        conv_channels=(16, 24, 40, 56),
        convs_per_scale=2,
        conv_kernel_size=5,
        downsampling_mode="max_pool",
    )
    convolutions = [
        layer for layer in model.encoder.modules() if isinstance(layer, nn.Conv2d)
    ]
    assert model.encoder.num_downsampling_stages == 3
    assert model.encoder.channels == (16, 24, 40, 56)
    assert len(model.encoder.stages) == 4
    assert model.component_head.in_channels == 56
    assert model.mean_head.in_channels == 56
    assert model.raw_variance_head.in_channels == 56
    assert all(layer.kernel_size == (5, 5) for layer in convolutions)
    assert not any(isinstance(layer, nn.ConvTranspose2d) for layer in model.encoder.modules())

    observations = torch.rand(2, 3 * 32 * 32) * 2.0 - 1.0
    logits, means, variances = model(observations)
    assert logits.shape == (2, 16, 5)
    assert means.shape == (2, 16, 5, 2)
    assert variances.shape == (2, 16, 5, 2)
    (logits.square().mean() + means.square().mean() + variances.mean()).backward()
    assert all(layer.weight.grad is not None for layer in convolutions)


def test_recognition_rejects_invalid_spatial_pyramid_channel_schedules():
    common = {
        "observation_dim": 3 * 32 * 32,
        "architecture": "conv",
        "codebook_structure": "spatial",
        "image_shape": (3, 32, 32),
        "spatial_grid_size": 4,
    }
    with pytest.raises(ValueError, match="one width per spatial scale"):
        RecognitionModel(**common, conv_channels=(32, 64))
    with pytest.raises(ValueError, match="positive integers"):
        RecognitionModel(**common, conv_channels=(32, 64, 96, 0))


def test_recognition_spatial_encoder_uses_arbitrary_latent_grid_as_bottleneck():
    model = RecognitionModel(
        observation_dim=3 * 32 * 32,
        num_components=5,
        latent_dim=2,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        spatial_grid_size=5,
    )
    logits, means, variances = model(torch.rand(2, 3 * 32 * 32))
    assert model.encoder.scale_shapes[-1] == (5, 5)
    assert logits.shape == (2, 25, 5)
    assert means.shape == (2, 25, 5, 2)
    assert variances.shape == (2, 25, 5, 2)
