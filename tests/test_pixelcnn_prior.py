from __future__ import annotations

import torch
import torch.nn.functional as F

from statistical_wake_sleep.models import (
    PixelCNNCategoricalPrior,
    WakeSleepModel,
)
from statistical_wake_sleep.objectives import wake_objective_terms


def test_pixelcnn_logits_are_causal_in_raster_order():
    torch.manual_seed(101)
    prior = PixelCNNCategoricalPrior(
        num_components=7,
        hidden_channels=8,
        num_layers=2,
    )
    component_maps = torch.randint(0, 7, (2, 49))
    changed_maps = component_maps.clone()
    changed_maps[:, 17:] = torch.randint(0, 7, (2, 32))

    original_logits = prior(component_maps)
    changed_logits = prior(changed_maps)

    # The logit at site 17 cannot see site 17 itself or any later site.
    torch.testing.assert_close(
        original_logits[:, :18],
        changed_logits[:, :18],
    )


def test_pixelcnn_joint_log_prob_matches_teacher_forced_sum():
    torch.manual_seed(102)
    prior = PixelCNNCategoricalPrior(
        num_components=5,
        hidden_channels=8,
        num_layers=2,
    )
    component_maps = torch.randint(0, 5, (3, 7, 7))

    logits = prior(component_maps)
    manual_log_prob = F.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=component_maps.reshape(3, 49).unsqueeze(-1),
    ).squeeze(-1).sum(dim=-1)

    actual_log_prob = prior.log_prob(component_maps)

    assert actual_log_prob.shape == (3,)
    torch.testing.assert_close(actual_log_prob, manual_log_prob)


def test_pixelcnn_ancestral_sampling_is_reproducible_and_valid():
    prior = PixelCNNCategoricalPrior(
        num_components=11,
        hidden_channels=8,
        num_layers=2,
    )
    first = prior.sample(
        4,
        generator=torch.Generator().manual_seed(103),
    )
    second = prior.sample(
        4,
        generator=torch.Generator().manual_seed(103),
    )

    assert first.shape == (4, 49)
    assert first.dtype == torch.long
    assert torch.all((first >= 0) & (first < 11))
    torch.testing.assert_close(first, second)


def test_pixelcnn_prior_integrates_with_spatial_generative_model():
    torch.manual_seed(104)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )

    indices, latent_vectors, observations = model.sample_prior(
        2,
        generator=torch.Generator().manual_seed(105),
    )
    log_prior, log_codebook, log_observation = model.log_joint_terms(
        observations,
        latent_vectors,
        indices,
    )

    assert indices.shape == (2, 49)
    assert latent_vectors.shape == (2, 49, 128)
    assert observations.shape == (2, 784)
    assert log_prior.shape == (2,)
    assert log_codebook.shape == (2,)
    assert log_observation.shape == (2,)
    assert torch.isfinite(log_prior).all()
    assert torch.isfinite(log_codebook).all()
    assert torch.isfinite(log_observation).all()


def test_pixelcnn_categorical_prior_receives_wake_gradients():
    torch.manual_seed(106)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )
    observations = torch.randint(0, 2, (2, 784)).float()

    terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(107),
        codebook_estimator="analytic",
    )
    terms.categorical_prior_nll.backward()

    gradients = [
        parameter.grad
        for parameter in model.generative.spatial_prior.parameters()
    ]
    assert gradients
    assert all(gradient is not None for gradient in gradients)
    assert any(torch.any(gradient != 0.0) for gradient in gradients)
    assert model.generative.codebook.logits.grad is None


def test_pixelcnn_prior_drives_standard_sleep_sampling():
    from statistical_wake_sleep.objectives import sleep_objective_terms

    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )

    terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(108),
    )

    assert torch.isfinite(terms.total)
    assert terms.diagnostics.component_indices.shape == (98,)
    assert terms.diagnostics.posterior_means.shape == (98, 128)


def test_pixelcnn_prior_completes_alternating_wake_sleep_step():
    from statistical_wake_sleep.config import TrainingConfig
    from statistical_wake_sleep.objectives import (
        ObjectiveConfig,
        RecognitionObjectiveWeights,
    )
    from statistical_wake_sleep.training import WakeSleepTrainer

    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        objective_config=ObjectiveConfig(
            recognition=RecognitionObjectiveWeights(
                mutual_information_reward=0.5,
            )
        ),
        wake_codebook_estimator="analytic",
        seed=109,
        device="cpu",
    )
    trainer = WakeSleepTrainer(model, config)
    observations = torch.randint(0, 2, (2, 784)).float()

    metrics = trainer.train_step(observations)

    assert torch.isfinite(torch.tensor(metrics.wake_loss))
    assert torch.isfinite(torch.tensor(metrics.sleep_loss))
    assert torch.isfinite(torch.tensor(metrics.mutual_information))



def test_pixelcnn_trainer_rejects_factorized_training_options():
    import pytest

    from statistical_wake_sleep.config import TrainingConfig
    from statistical_wake_sleep.training import WakeSleepTrainer

    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
    )

    with pytest.raises(ValueError, match="standard Sleep sampling"):
        WakeSleepTrainer(
            model,
            TrainingConfig(
                epochs=1,
                sleep_component_sampling="stratified",
                device="cpu",
            ),
        )



def test_default_pixelcnn_receptive_field_covers_full_spatial_grid():
    prior = PixelCNNCategoricalPrior(
        num_components=7,
        hidden_channels=8,
    )

    # Make one deterministic path from input site (0, 0) to output site
    # (6, 6): the type-A input convolution plus five type-B layers.
    with torch.no_grad():
        for module in prior.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.weight.zero_()
                if module.bias is not None:
                    module.bias.zero_()

        prior.input_conv.weight[0, 1, 0, 0] = 1.0
        for layer in prior.hidden_convs:
            layer.weight[0, 0, 0, 0] = 1.0
        prior.output_conv.weight[0, 0, 0, 0] = 1.0

    component_maps = torch.zeros((1, 49), dtype=torch.long)
    changed_maps = component_maps.clone()
    changed_maps[0, 0] = 1

    original_logits = prior(component_maps)
    changed_logits = prior(changed_maps)

    assert changed_logits[0, 48, 0] > original_logits[0, 48, 0]
