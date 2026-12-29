from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import (
    PixelCNNCategoricalPrior,
    RecognitionModel,
    StandardNormalSpatialPrior,
    WakeSleepModel,
)
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
    sleep_objective_terms,
    wake_objective_terms,
)
from statistical_wake_sleep.training import WakeSleepTrainer


def _shared_model(
    *,
    pixelcnn_condition_on_shared_latents: bool = True,
) -> WakeSleepModel:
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
        pixelcnn_condition_on_shared_latents=(
            pixelcnn_condition_on_shared_latents
        ),
        shared_conditioning_layers=2,
    )


def test_standard_normal_spatial_prior_shapes_and_density() -> None:
    prior = StandardNormalSpatialPrior((3, 5), latent_dim=4)
    shared_latents = prior.sample(
        2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        generator=torch.Generator().manual_seed(801),
    )

    assert shared_latents.shape == (2, 3, 5, 4)
    expected = -0.5 * (
        math.log(2.0 * math.pi) + shared_latents.square()
    ).sum(dim=(-3, -2, -1))
    torch.testing.assert_close(prior.log_prob(shared_latents), expected)


def test_shared_recognition_posterior_shapes_and_conditioning() -> None:
    torch.manual_seed(802)
    recognition = RecognitionModel(
        observation_dim=784,
        num_components=5,
        latent_dim=16,
        architecture="conv",
        codebook_structure="spatial",
        image_shape=(1, 28, 28),
        spatial_grid_size=7,
        conv_channels=(8, 8, 16),
        shared_latent=True,
        shared_conditioning_layers=2,
    )
    observations = torch.rand(2, 784)

    context = recognition.encode_shared_context(observations)
    assert context.mean.shape == (2, 7, 7, 16)
    assert context.variance.shape == (2, 7, 7, 16)
    assert torch.all(context.variance > 0)

    shared_latents = recognition.sample_shared_from_context(
        context,
        generator=torch.Generator().manual_seed(803),
    )
    assert shared_latents.shape == (2, 7, 7, 16)

    logits, means, variances = recognition.conditional_parameters_from_context(
        context,
        shared_latents,
    )
    assert logits.shape == (2, 49, 5)
    assert means.shape == (2, 49, 5, 16)
    assert variances.shape == (2, 49, 5, 16)
    assert torch.all(variances > 0)

    changed_shared_latents = shared_latents + 0.25
    changed_logits, _, _ = recognition.conditional_parameters_from_context(
        context,
        changed_shared_latents,
    )
    assert not torch.allclose(logits, changed_logits)

    log_q_shared = recognition.shared_log_prob_from_context(
        context,
        shared_latents,
    )
    assert log_q_shared.shape == (2,)
    assert torch.isfinite(log_q_shared).all()


def test_conditional_pixelcnn_is_causal_and_uses_shared_latents() -> None:
    torch.manual_seed(804)
    prior = PixelCNNCategoricalPrior(
        num_components=5,
        hidden_channels=8,
        num_layers=2,
        grid_shape=(3, 3),
        condition_on_shared_latents=True,
        shared_latent_dim=4,
        conditioning_layers=2,
    )
    component_maps = torch.randint(0, 5, (2, 9))
    shared_latents = torch.randn(2, 3, 3, 4)

    logits = prior(component_maps, shared_latents)
    assert logits.shape == (2, 9, 5)

    changed_maps = component_maps.clone()
    changed_maps[:, 5:] = torch.randint(0, 5, (2, 4))
    changed_logits = prior(changed_maps, shared_latents)
    # A change at raster position 5 cannot affect predictions through site 5.
    torch.testing.assert_close(logits[:, :6], changed_logits[:, :6])

    changed_shared_latents = shared_latents + torch.randn_like(shared_latents)
    conditioned_logits = prior(component_maps, changed_shared_latents)
    assert not torch.allclose(logits, conditioned_logits)

    manual_log_prob = F.log_softmax(logits, dim=-1).gather(
        dim=-1,
        index=component_maps.unsqueeze(-1),
    ).squeeze(-1).sum(dim=-1)
    torch.testing.assert_close(
        prior.log_prob(component_maps, shared_latents),
        manual_log_prob,
    )

    first = prior.sample(
        2,
        shared_latents,
        generator=torch.Generator().manual_seed(805),
    )
    second = prior.sample(
        2,
        shared_latents,
        generator=torch.Generator().manual_seed(805),
    )
    assert first.shape == (2, 9)
    assert torch.equal(first, second)
    assert torch.all((first >= 0) & (first < 5))


def test_shared_model_samples_and_scores_complete_joint() -> None:
    torch.manual_seed(806)
    model = _shared_model()

    shared_latents, component_indices, latent_vectors, observations = (
        model.sample_prior_joint(
            2,
            generator=torch.Generator().manual_seed(807),
        )
    )
    assert shared_latents.shape == (2, 7, 7, 16)
    assert component_indices.shape == (2, 49)
    assert latent_vectors.shape == (2, 49, 16)
    assert observations.shape == (2, 784)

    generative_terms = model.log_joint_terms(
        observations,
        latent_vectors,
        component_indices,
        shared_latents=shared_latents,
    )
    assert len(generative_terms) == 4
    assert all(term.shape == (2,) for term in generative_terms)
    joint_log_prob = model.log_joint(
        observations,
        latent_vectors,
        component_indices,
        shared_latents=shared_latents,
    )
    torch.testing.assert_close(joint_log_prob, sum(generative_terms))
    assert torch.isfinite(joint_log_prob).all()

    posterior_shared, posterior_components, posterior_latents = (
        model.sample_posterior_joint(
            observations,
            generator=torch.Generator().manual_seed(808),
        )
    )
    assert posterior_shared.shape == (2, 7, 7, 16)
    assert posterior_components.shape == (2, 49)
    assert posterior_latents.shape == (2, 49, 16)

    posterior_terms = model.log_posterior_joint_terms(
        observations,
        posterior_shared,
        posterior_latents,
        posterior_components,
    )
    assert len(posterior_terms) == 3
    assert posterior_terms[0].shape == (2,)
    assert posterior_terms[1].shape == (2, 49)
    assert posterior_terms[2].shape == (2, 49)
    posterior_log_prob = model.log_posterior(
        observations,
        posterior_latents,
        posterior_components,
        shared_latents=posterior_shared,
    )
    expected_posterior_log_prob = (
        posterior_terms[0]
        + posterior_terms[1].sum(dim=-1)
        + posterior_terms[2].sum(dim=-1)
    )
    torch.testing.assert_close(
        posterior_log_prob,
        expected_posterior_log_prob,
    )
    assert torch.isfinite(posterior_log_prob).all()


def test_shared_model_supports_unconditional_pixelcnn_ablation() -> None:
    model = _shared_model(pixelcnn_condition_on_shared_latents=False)
    shared_latents, component_indices, latent_vectors, observations = (
        model.sample_prior_joint(
            1,
            generator=torch.Generator().manual_seed(809),
        )
    )

    assert shared_latents.shape == (1, 7, 7, 16)
    assert model.generative.spatial_prior.condition_on_shared_latents is False
    log_prior = model.generative.log_categorical_prior(
        component_indices,
        shared_latents=shared_latents,
    )
    assert log_prior.shape == (1,)
    assert torch.isfinite(log_prior).all()
    assert model.generative.decoder.log_prob(
        observations,
        latent_vectors,
        shared_latents,
    ).shape == (1,)


def test_shared_latent_wake_and_sleep_losses_have_correct_gradients() -> None:
    torch.manual_seed(810)
    model = _shared_model()
    observations = torch.randint(0, 2, (2, 784)).float()

    wake_terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(811),
    )
    assert wake_terms.shared_latent_prior_nll is not None
    assert torch.isfinite(wake_terms.total)
    model.zero_grad(set_to_none=True)
    wake_terms.total.backward()

    prior_conditioner = model.generative.spatial_prior.conditioning_network
    decoder_projection = model.generative.decoder.spatial_pyramid.projection
    assert prior_conditioner[0].weight.grad is not None
    assert decoder_projection.weight.grad is not None
    assert torch.isfinite(prior_conditioner[0].weight.grad).all()
    assert torch.isfinite(decoder_projection.weight.grad).all()

    sleep_terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(812),
    )
    assert sleep_terms.shared_gaussian_posterior_nll is not None
    assert torch.isfinite(sleep_terms.total)
    model.zero_grad(set_to_none=True)
    sleep_terms.total.backward()

    assert model.recognition.shared_mean_head.weight.grad is not None
    assert model.recognition.shared_conditioning_network[0].weight.grad is not None
    assert torch.isfinite(
        model.recognition.shared_mean_head.weight.grad
    ).all()
    assert torch.isfinite(
        model.recognition.shared_conditioning_network[0].weight.grad
    ).all()


def test_shared_latent_trainer_objective_totals_match_weighted_terms() -> None:
    torch.manual_seed(813)
    model = _shared_model()
    observations = torch.randint(0, 2, (2, 784)).float()
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=1.1,
            categorical_prior_nll=0.7,
            codebook_nll=0.6,
            shared_latent_prior_nll=0.4,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.9,
            conditional_gaussian_posterior_nll=0.8,
            shared_gaussian_posterior_nll=0.5,
            moment_matching=0.3,
            moment_matching_variance_weight=1.5,
        ),
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.25,
            conditional_codebook_kl=0.2,
            commitment_mse=0.1,
            standard_normal_kl=0.05,
        ),
        generative_regularizers=GenerativeRegularizerWeights(
            codebook_standard_normal_kl=0.1,
        ),
    )
    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            epochs=1,
            learning_rate=1e-3,
            seed=813,
            device="cpu",
            wake_codebook_estimator="analytic",
            objective_config=objective_config,
        ),
    )

    metrics = trainer.train_step(observations)
    wake_weights = objective_config.wake
    sleep_weights = objective_config.sleep
    recognition_weights = objective_config.recognition
    generative_weights = objective_config.generative_regularizers

    assert metrics.wake_shared_latent_prior_nll != 0.0
    assert metrics.sleep_shared_gaussian_posterior_nll != 0.0

    expected_wake_loss = (
        wake_weights.decoder_nll * metrics.wake_decoder_nll
        + wake_weights.categorical_prior_nll
        * metrics.wake_categorical_prior_nll
        + wake_weights.codebook_nll * metrics.wake_codebook_nll
        + wake_weights.shared_latent_prior_nll
        * metrics.wake_shared_latent_prior_nll
    )
    expected_sleep_loss = (
        sleep_weights.categorical_posterior_nll
        * metrics.sleep_categorical_posterior_nll
        + sleep_weights.conditional_gaussian_posterior_nll
        * metrics.sleep_conditional_gaussian_posterior_nll
        + sleep_weights.shared_gaussian_posterior_nll
        * metrics.sleep_shared_gaussian_posterior_nll
        + sleep_weights.moment_matching
        * (
            metrics.sleep_moment_matching_mean_mse
            + sleep_weights.moment_matching_variance_weight
            * metrics.sleep_moment_matching_variance_mse
        )
    )
    expected_generative_objective = (
        expected_wake_loss
        + generative_weights.categorical_prior_uniform_kl
        * metrics.generative_categorical_prior_uniform_kl
        + generative_weights.codebook_standard_normal_kl
        * metrics.generative_codebook_standard_normal_kl
    )
    expected_recognition_objective = (
        expected_sleep_loss
        - recognition_weights.mutual_information_reward
        * metrics.mutual_information
        + recognition_weights.categorical_prior_kl
        * metrics.recognition_categorical_prior_kl
        + recognition_weights.conditional_codebook_kl
        * metrics.recognition_conditional_codebook_kl
        + recognition_weights.commitment_mse
        * metrics.recognition_soft_commitment_mse_per_dimension
        + recognition_weights.standard_normal_kl
        * metrics.recognition_standard_normal_kl
    )

    assert metrics.wake_loss == pytest.approx(expected_wake_loss, rel=1e-6)
    assert metrics.sleep_loss == pytest.approx(expected_sleep_loss, rel=1e-6)
    assert metrics.generative_objective == pytest.approx(
        expected_generative_objective,
        rel=1e-6,
    )
    assert metrics.recognition_objective == pytest.approx(
        expected_recognition_objective,
        rel=1e-6,
    )

