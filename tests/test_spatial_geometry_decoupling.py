from __future__ import annotations

import math

import pytest
import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    SleepLossWeights,
    sleep_objective_terms,
    wake_objective_terms,
)
from statistical_wake_sleep.training import WakeSleepTrainer


def make_independent_geometry_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=7,
        latent_dim=128,
        observation_dim=3 * 32 * 32,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=4,
        prior_layers=1,
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=2,
        recognition_conv_layers=3,
        decoder_conv_layers=2,
        spatial_grid_size=5,
    )


def test_recognition_pixelcnn_and_dmol_support_independent_geometry():
    torch.manual_seed(91)
    model = make_independent_geometry_model()
    observations = torch.rand(2, 3 * 32 * 32) * 2.0 - 1.0

    logits, means, variances = model.recognition(observations)
    assert model.num_components == 7
    assert model.num_latent_positions == 25
    assert model.spatial_grid_shape == (5, 5)
    assert logits.shape == (2, 25, 7)
    assert means.shape == (2, 25, 7, 128)
    assert variances.shape == (2, 25, 7, 128)

    component_maps, latent_vectors, generated = model.sample_prior(
        2,
        generator=torch.Generator().manual_seed(92),
    )
    prior_logits = model.generative.spatial_prior(component_maps)
    prior_log_prob = model.generative.spatial_prior.log_prob(component_maps)
    decoder_parameters = model.generative.decoder(latent_vectors)
    decoder_log_prob = model.generative.decoder.log_prob(
        observations,
        latent_vectors,
    )

    assert component_maps.shape == (2, 25)
    assert torch.all((component_maps >= 0) & (component_maps < 7))
    assert prior_logits.shape == (2, 25, 7)
    assert prior_log_prob.shape == (2,)
    assert latent_vectors.shape == (2, 25, 128)
    assert decoder_parameters.shape == (2, 20, 32, 32)
    assert generated.shape == (2, 3072)
    assert decoder_log_prob.shape == (2,)
    assert torch.isfinite(prior_log_prob).all()
    assert torch.isfinite(decoder_log_prob).all()
    assert torch.isfinite(generated).all()

    wake_terms = wake_objective_terms(
        model,
        observations,
        generator=torch.Generator().manual_seed(93),
        codebook_estimator="analytic",
    )
    assert all(
        torch.isfinite(term)
        for term in (
            wake_terms.decoder_nll,
            wake_terms.categorical_prior_nll,
            wake_terms.codebook_nll,
            wake_terms.total,
        )
    )
    wake_terms.total.backward()
    assert model.generative.spatial_prior.output_conv.weight.grad is not None
    assert torch.isfinite(
        model.generative.spatial_prior.output_conv.weight.grad
    ).all()
    assert model.generative.decoder.network[-1].weight.grad is not None
    assert torch.isfinite(
        model.generative.decoder.network[-1].weight.grad
    ).all()

    model.zero_grad(set_to_none=True)
    sleep_terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(94),
    )
    assert torch.isfinite(sleep_terms.total)
    sleep_terms.total.backward()
    assert model.recognition.component_head.weight.grad is not None
    assert torch.isfinite(
        model.recognition.component_head.weight.grad
    ).all()

    model.zero_grad(set_to_none=True)
    moment_terms = sleep_objective_terms(
        model,
        batch_size=2,
        generator=torch.Generator().manual_seed(941),
    )
    moment_loss = (
        moment_terms.moment_matching_mean_mse
        + moment_terms.moment_matching_variance_mse
    )
    assert torch.isfinite(moment_loss)

    # PixelCNN has a joint map prior rather than a single factorized
    # component marginal, so the aggregate moment loss uses batch frequencies.
    indices = moment_terms.diagnostics.component_indices
    counts = torch.bincount(indices, minlength=model.num_components)
    empirical_weights = counts.to(
        dtype=moment_terms.diagnostics.posterior_means.dtype
    )
    empirical_weights = empirical_weights / empirical_weights.sum()
    means = moment_terms.diagnostics.posterior_means
    variances = moment_terms.diagnostics.posterior_variances
    safe_counts = counts.clamp_min(1).to(dtype=means.dtype)
    recovered_means = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, means) / safe_counts.unsqueeze(-1)
    recovered_second = (variances + means.square())
    recovered_second = means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, recovered_second) / safe_counts.unsqueeze(-1)
    recovered_variances = recovered_second - recovered_means.square()
    expected_mean_mse = (
        empirical_weights
        * (recovered_means - moment_terms.diagnostics.codebook_means)
        .square()
        .sum(dim=-1)
    ).sum()
    expected_variance_mse = (
        empirical_weights
        * (recovered_variances - moment_terms.diagnostics.codebook_variances)
        .square()
        .sum(dim=-1)
    ).sum()
    torch.testing.assert_close(
        moment_terms.moment_matching_mean_mse,
        expected_mean_mse,
    )
    torch.testing.assert_close(
        moment_terms.moment_matching_variance_mse,
        expected_variance_mse,
    )

    moment_loss.backward()
    assert model.recognition.mean_head.weight.grad is not None
    assert model.recognition.raw_variance_head.weight.grad is not None
    assert model.recognition.component_head.weight.grad is None
    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )


@pytest.mark.parametrize("codebook_update", ["gradient", "online-moments"])
def test_training_step_supports_independent_geometry_and_codebook_updates(
    codebook_update: str,
):
    torch.manual_seed(95)
    model = make_independent_geometry_model()
    batch_size = 2
    num_positions = 25
    observations = torch.rand(batch_size, 3072) * 2.0 - 1.0
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-4,
        codebook_update=codebook_update,
        objective_config=ObjectiveConfig(
            sleep=SleepLossWeights(
                moment_matching=0.1,
                moment_matching_variance_weight=1.0,
            )
        ),
        online_moments_reference_batch_size=batch_size * num_positions,
        sleep_diagnostics_reference_batch_size=batch_size * num_positions,
        device="cpu",
        seed=96,
    )
    trainer = WakeSleepTrainer(model, config)

    metrics = trainer.train_step(observations)

    assert metrics.batch_size == batch_size
    assert math.isfinite(metrics.wake_loss)
    assert math.isfinite(metrics.sleep_loss)
    assert math.isfinite(metrics.sleep_moment_matching_loss)
    assert metrics.sleep_moment_matching_loss >= 0.0
    assert model.num_components == 7
    assert model.num_latent_positions == num_positions

    if codebook_update == "online-moments":
        assert trainer.codebook_moment_updater is not None
        assert trainer.codebook_moment_updater.num_updates == 1
        assert not model.generative.codebook.means.requires_grad
        assert not model.generative.codebook.raw_variances.requires_grad
    else:
        assert trainer.codebook_moment_updater is None
        assert model.generative.codebook.means.requires_grad
        assert model.generative.codebook.raw_variances.requires_grad
