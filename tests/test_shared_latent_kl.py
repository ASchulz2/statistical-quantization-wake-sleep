from __future__ import annotations

import pytest
import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    shared_latent_kl,
)
from statistical_wake_sleep.training import WakeSleepTrainer


def make_shared_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=5,
        latent_dim=16,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
        image_shape=(1, 28, 28),
        spatial_grid_size=7,
        recognition_conv_channels=(8, 8, 16),
        decoder_conv_channels=(16, 8, 8),
        shared_latent=True,
        shared_conditioning_layers=2,
    )


def test_shared_latent_kl_matches_warmup_scaling_and_manual_calculation() -> None:
    torch.manual_seed(1501)
    model = make_shared_model()
    observations = torch.rand(3, 784)
    context = model.recognition.encode_shared_context(observations)

    expected = 0.5 * (
        context.mean.square()
        + context.variance
        - context.variance.log()
        - 1.0
    ).sum(dim=(-3, -2, -1)).mean()

    actual = shared_latent_kl(
        model,
        observations,
        shared_context=context,
    )

    torch.testing.assert_close(actual, expected)
    assert actual.ndim == 0
    assert torch.isfinite(actual)
    assert actual.item() >= 0.0


def test_shared_latent_kl_only_updates_recognition_parameters() -> None:
    torch.manual_seed(1502)
    model = make_shared_model()
    observations = torch.rand(2, 784)
    model.zero_grad(set_to_none=True)

    loss = shared_latent_kl(model, observations)
    loss.backward()

    assert any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in model.recognition.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.generative.parameters()
    )


def test_shared_latent_kl_is_included_in_recognition_training_objective() -> None:
    torch.manual_seed(1503)
    model = make_shared_model()
    observations = torch.randint(0, 2, (2, 784)).float()
    weight = 0.05
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(shared_latent_kl=weight)
    )
    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            learning_rate=1e-3,
            objective_config=objective_config,
            device="cpu",
        ),
    )

    metrics = trainer.train_step(observations)

    assert metrics.recognition_shared_latent_kl > 0.0
    assert metrics.recognition_objective == pytest.approx(
        metrics.sleep_loss
        + weight * metrics.recognition_shared_latent_kl
    )
    assert metrics.wake_loss >= 0.0
    assert metrics.sleep_loss >= 0.0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_shared_latent_kl_weight_requires_shared_latent_model() -> None:
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(shared_latent_kl=0.05)
    )

    with pytest.raises(ValueError, match="requires shared_latent=True"):
        WakeSleepTrainer(
            model,
            TrainingConfig(
                objective_config=objective_config,
                device="cpu",
            ),
        )


def test_shared_latent_kl_rejects_non_shared_model() -> None:
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )

    with pytest.raises(ValueError, match="requires shared_latent=True"):
        shared_latent_kl(model, torch.rand(2, 12))
