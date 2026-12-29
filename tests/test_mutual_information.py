import torch

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    categorical_mutual_information,
)


def create_model() -> WakeSleepModel:
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


def test_mutual_information_matches_manual_calculation():
    model = create_model()
    observations = torch.rand(8, 12)

    probabilities = model.recognition.component_probs(observations)
    aggregate = probabilities.mean(dim=0)

    tiny = torch.finfo(probabilities.dtype).tiny

    expected = -(
        aggregate * aggregate.clamp_min(tiny).log()
    ).sum() + (
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1).mean()

    actual = categorical_mutual_information(model, observations)

    torch.testing.assert_close(actual, expected)


def test_uniform_predictions_have_zero_mutual_information():
    model = create_model()
    observations = torch.rand(8, 12)

    with torch.no_grad():
        model.recognition.component_head.weight.zero_()
        model.recognition.component_head.bias.zero_()

    actual = categorical_mutual_information(model, observations)

    torch.testing.assert_close(actual, torch.tensor(0.0), atol=1e-7, rtol=0.0)


def test_mutual_information_gradients_only_reach_recognition():
    model = create_model()
    observations = torch.rand(8, 12)

    model.zero_grad(set_to_none=True)

    mutual_information = categorical_mutual_information(
        model,
        observations,
    )
    mutual_information.backward()

    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )

    assert any(
        parameter.grad is not None
        for parameter in model.recognition_parameters()
    )


def test_mutual_information_is_nonnegative_and_bounded():
    model = create_model()
    observations = torch.rand(16, 12)

    actual = categorical_mutual_information(model, observations)

    assert actual.item() >= -1e-6
    assert actual.item() <= torch.log(torch.tensor(4.0)).item() + 1e-6


def test_spatial_mutual_information_is_additive_over_latent_sites():
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    observations = torch.rand(3, 784)
    probabilities = model.recognition.component_probs(observations)
    aggregate = probabilities.mean(dim=0)
    tiny = torch.finfo(probabilities.dtype).tiny
    aggregate_entropy = -(
        aggregate * aggregate.clamp_min(tiny).log()
    ).sum(dim=-1)
    conditional_entropy = -(
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1).mean(dim=0)
    expected = (aggregate_entropy - conditional_entropy).sum()

    actual = categorical_mutual_information(model, observations)
    torch.testing.assert_close(actual, expected)
