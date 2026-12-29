
from dataclasses import asdict

import pytest
import torch

import statistical_wake_sleep.evaluation.metrics as evaluation_metrics
from statistical_wake_sleep.evaluation import evaluate_model
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives.wake import (
    expected_codebook_log_prob,
)


@pytest.fixture
def model() -> WakeSleepModel:
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.fixture
def observations() -> torch.Tensor:
    torch.manual_seed(456)
    return torch.randint(0, 2, (5, 12)).float()


def test_validation_metrics_have_expected_shapes_and_ranges(
    model,
    observations,
):
    labels = torch.arange(observations.shape[0])
    loader = [
        (observations[:3], labels[:3]),
        (observations[3:], labels[3:]),
    ]

    metrics = evaluate_model(
        model,
        loader,
        device="cpu",
        seed=17,
    )

    assert metrics.num_samples == 5
    assert metrics.num_batches == 2
    assert metrics.posterior_samples_per_observation == 1

    assert torch.isfinite(torch.tensor(metrics.validation_wake_loss))
    assert torch.isfinite(torch.tensor(metrics.reconstruction_nll))
    assert metrics.reconstruction_nll >= 0.0

    assert metrics.mean_posterior_entropy_nats >= 0.0
    assert metrics.aggregate_posterior_entropy_nats >= 0.0
    assert 1.0 <= metrics.aggregate_posterior_perplexity <= 4.0

    assert 0 < metrics.hard_components_used <= 4
    assert 0.0 < metrics.hard_component_utilization <= 1.0
    assert sum(metrics.hard_component_counts) == 5

    assert len(metrics.aggregate_posterior_probs) == 4
    assert sum(metrics.aggregate_posterior_probs) == pytest.approx(1.0)

    assert metrics.prior_entropy_nats >= 0.0
    assert 1.0 <= metrics.prior_perplexity <= 4.0
    assert sum(metrics.prior_probs) == pytest.approx(1.0)

    assert metrics.codebook_variance_min > 0.0
    assert metrics.codebook_variance_min <= metrics.codebook_variance_mean
    assert metrics.codebook_variance_mean <= metrics.codebook_variance_max

    assert metrics.recognition_soft_commitment_mse_per_dimension >= 0.0
    assert metrics.recognition_conditional_gaussian_kl_nats >= 0.0
    assert metrics.recognition_conditional_gaussian_kl_nats_per_dimension >= 0.0

    assert metrics.recognition_conditional_gaussian_kl_mean_nats >= 0.0
    assert metrics.recognition_conditional_gaussian_kl_variance_nats >= 0.0

    assert len(
        metrics.recognition_soft_commitment_contribution_by_component
    ) == 4
    assert len(
        metrics.recognition_conditional_gaussian_kl_contribution_by_component
    ) == 4
    assert len(
        metrics.recognition_conditional_gaussian_kl_mean_contribution_by_component
    ) == 4
    assert len(
        metrics.recognition_conditional_gaussian_kl_variance_contribution_by_component
    ) == 4

    assert sum(
        metrics.recognition_soft_commitment_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_soft_commitment_mse_per_dimension,
        rel=1e-6,
    )

    assert sum(
        metrics.recognition_conditional_gaussian_kl_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_conditional_gaussian_kl_nats,
        rel=1e-6,
    )

    assert len(metrics.aggregate_posterior_probs_by_position) == 1
    assert len(metrics.prior_probs_by_position) == 1
    assert len(metrics.hard_component_counts_by_position) == 1
    assert sum(metrics.hard_component_counts_by_position[0]) == 5
    assert sum(metrics.aggregate_posterior_probs_by_position[0]) == pytest.approx(
        1.0
    )


def test_spatial_validation_metrics_preserve_position_resolved_statistics(
    monkeypatch,
):
    torch.manual_seed(321)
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

    # Supply deterministic site-specific prior maps so this test exercises
    # position-wise marginal accounting without 256 autoregressive samples.
    prior_maps = torch.arange(49).unsqueeze(0).expand(256, -1).clone()
    monkeypatch.setattr(
        model.generative,
        "sample_component_indices",
        lambda num_samples, generator=None: prior_maps[:num_samples],
    )

    training_mode = model.training
    model.eval()
    with torch.no_grad():
        logits, posterior_means, posterior_variances = (
            model.recognition(observations)
        )
        probabilities_by_position = torch.softmax(
            logits,
            dim=-1,
        ).reshape(2, 49, 49).to(dtype=torch.float64)
        means_by_position = posterior_means.reshape(
            2,
            49,
            49,
            128,
        ).to(dtype=torch.float64)
        variances_by_position = posterior_variances.reshape(
            2,
            49,
            49,
            128,
        ).to(dtype=torch.float64)
        component_mass = probabilities_by_position.sum(dim=0).unsqueeze(-1)
        expected_component_means = (
            probabilities_by_position.unsqueeze(-1) * means_by_position
        ).sum(dim=0) / component_mass
        expected_within_variance = (
            probabilities_by_position.unsqueeze(-1) * variances_by_position
        ).sum(dim=0) / component_mass
        expected_between_variance = (
            (
                probabilities_by_position.unsqueeze(-1)
                * means_by_position.square()
            ).sum(dim=0)
            / component_mass
            - expected_component_means.square()
        ).clamp_min(0.0)
        expected_total_variance = (
            expected_within_variance + expected_between_variance
        )
    model.train(training_mode)

    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=29,
    )

    posterior_by_position = torch.tensor(
        metrics.aggregate_posterior_probs_by_position,
        dtype=torch.float64,
    )
    prior_by_position = torch.tensor(
        metrics.prior_probs_by_position,
        dtype=torch.float64,
    )
    hard_counts_by_position = torch.tensor(
        metrics.hard_component_counts_by_position,
        dtype=torch.long,
    )

    assert posterior_by_position.shape == (49, 49)
    assert prior_by_position.shape == (49, 49)
    assert hard_counts_by_position.shape == (49, 49)

    torch.testing.assert_close(
        posterior_by_position.sum(dim=-1),
        torch.ones(49, dtype=torch.float64),
    )
    torch.testing.assert_close(
        prior_by_position.sum(dim=-1),
        torch.ones(49, dtype=torch.float64),
    )
    assert torch.all(hard_counts_by_position.sum(dim=-1) == 2)

    # Marginalizing the position-resolved matrices reproduces the legacy
    # pooled component diagnostics.
    torch.testing.assert_close(
        posterior_by_position.mean(dim=0),
        torch.tensor(metrics.aggregate_posterior_probs, dtype=torch.float64),
    )
    torch.testing.assert_close(
        prior_by_position.mean(dim=0),
        torch.tensor(metrics.prior_probs, dtype=torch.float64),
    )
    assert tuple(hard_counts_by_position.sum(dim=0).tolist()) == (
        metrics.hard_component_counts
    )

    # The deterministic prior map assigns a distinct component to each site.
    assert prior_by_position[0, 0] > prior_by_position[0, 1]
    assert prior_by_position[1, 1] > prior_by_position[1, 0]

    assert len(metrics.aggregate_posterior_entropy_by_position_nats) == 49
    assert len(metrics.mean_posterior_entropy_by_position_nats) == 49
    assert len(metrics.prior_entropy_by_position_nats) == 49
    assert len(metrics.mutual_information_by_position_nats) == 49
    assert len(metrics.aggregate_posterior_prior_kl_by_position_nats) == 49
    assert len(metrics.hard_components_used_by_position) == 49
    assert len(metrics.recognition_posterior_mean_vectors_by_position) == 49
    assert all(
        len(vector) == 128
        for vector in metrics.recognition_posterior_mean_vectors_by_position
    )

    component_means_by_position = torch.tensor(
        metrics.recognition_component_mean_vectors_by_position,
        dtype=torch.float64,
    )
    assert component_means_by_position.shape == (49, 49, 128)
    torch.testing.assert_close(
        component_means_by_position,
        expected_component_means,
        atol=1e-10,
        rtol=1e-8,
    )

    variance_fields = (
        "recognition_within_component_variance_by_position_component",
        "recognition_between_observation_variance_by_position_component",
        "recognition_total_posterior_variance_by_position_component",
    )
    expected_variances = (
        expected_within_variance,
        expected_between_variance,
        expected_total_variance,
    )
    for field, expected in zip(
        variance_fields,
        expected_variances,
        strict=True,
    ):
        actual = torch.tensor(
            getattr(metrics, field),
            dtype=torch.float64,
        )
        assert actual.shape == (49, 49, 128)
        torch.testing.assert_close(
            actual,
            expected,
            atol=1e-10,
            rtol=1e-8,
        )

    assert sum(
        metrics.mutual_information_by_position_nats
    ) == pytest.approx(metrics.mutual_information_x_k_nats)
    assert sum(
        metrics.aggregate_posterior_prior_kl_by_position_nats
    ) == pytest.approx(metrics.aggregate_posterior_prior_kl_nats)
    assert sum(
        metrics.aggregate_posterior_entropy_by_position_nats
    ) / 49 == pytest.approx(metrics.aggregate_posterior_entropy_nats)
    assert sum(
        metrics.mean_posterior_entropy_by_position_nats
    ) / 49 == pytest.approx(metrics.mean_posterior_entropy_nats)


def test_validation_metrics_match_manual_calculation(
    model,
    observations,
):
    seed = 17
    num_posterior_samples = 2
    generator = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        probabilities = model.recognition.component_probs(observations)

        tiny = torch.finfo(probabilities.dtype).tiny

        posterior_entropy = -(
            probabilities
            * probabilities.clamp_min(tiny).log()
        ).sum(dim=-1).mean()

        aggregate_posterior = probabilities.mean(dim=0)

        aggregate_entropy = -(
            aggregate_posterior
            * aggregate_posterior.clamp_min(tiny).log()
        ).sum()

        expected_counts = torch.bincount(
            probabilities.argmax(dim=-1),
            minlength=model.num_components,
        )

        wake_loss_sum = 0.0
        reconstruction_nll_sum = 0.0

        for _ in range(num_posterior_samples):
            indices, latent = model.sample_posterior(
                observations,
                generator=generator,
            )

            wake_loss_sum += (
                -model.log_joint(
                    observations,
                    latent,
                    indices,
                ).sum().item()
            )

            reconstruction_nll_sum += (
                -model.generative.decoder.log_prob(
                    observations,
                    latent,
                ).sum().item()
            )

    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=seed,
        num_posterior_samples=num_posterior_samples,
    )

    denominator = observations.shape[0] * num_posterior_samples

    torch.testing.assert_close(
        torch.tensor(metrics.validation_wake_loss),
        torch.tensor(wake_loss_sum / denominator),
    )

    torch.testing.assert_close(
        torch.tensor(metrics.reconstruction_nll),
        torch.tensor(reconstruction_nll_sum / denominator),
    )

    torch.testing.assert_close(
        torch.tensor(metrics.mean_posterior_entropy_nats),
        posterior_entropy,
    )

    torch.testing.assert_close(
        torch.tensor(metrics.aggregate_posterior_entropy_nats),
        aggregate_entropy,
    )

    assert metrics.hard_component_counts == tuple(
        expected_counts.tolist()
    )


@pytest.mark.parametrize(
    ("estimator", "include_expected_codebook"),
    [
        ("posterior", True),
        ("analytic", True),
        ("disabled", False),
    ],
)
def test_validation_wake_loss_respects_codebook_estimator(
    model,
    observations,
    estimator,
    include_expected_codebook,
):
    seed = 23
    num_posterior_samples = 2
    generator = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        logits, posterior_means, posterior_variances = (
            model.recognition(observations)
        )

        responsibilities = torch.softmax(logits, dim=-1)

        expected_codebook = expected_codebook_log_prob(
            model.generative.codebook,
            responsibilities,
            posterior_means,
            posterior_variances,
        )

        wake_loss_sum = 0.0

        for _ in range(num_posterior_samples):
            component_indices, latent_vectors = (
                model.recognition.sample_from_parameters(
                    logits,
                    posterior_means,
                    posterior_variances,
                    generator=generator,
                )
            )

            log_prob = (
                model.generative.codebook.log_prior(component_indices)
                + model.generative.decoder.log_prob(
                    observations,
                    latent_vectors,
                )
            )

            if include_expected_codebook:
                log_prob = log_prob + expected_codebook

            wake_loss_sum += -log_prob.sum().item()

    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=seed,
        num_posterior_samples=num_posterior_samples,
        wake_codebook_estimator=estimator,
    )

    expected_wake_loss = wake_loss_sum / (
        observations.shape[0] * num_posterior_samples
    )

    assert metrics.validation_wake_loss == pytest.approx(
        expected_wake_loss,
        rel=1e-6,
    )


def test_validation_is_reproducible(model, observations):
    first = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=123,
        num_posterior_samples=3,
    )

    second = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=123,
        num_posterior_samples=3,
    )

    assert first == second


@pytest.mark.parametrize(
    "initial_training_mode",
    [True, False],
)
def test_evaluation_restores_original_model_mode(
    model,
    observations,
    initial_training_mode,
):
    model.train(initial_training_mode)

    evaluate_model(
        model,
        [observations],
        device="cpu",
    )

    assert model.training is initial_training_mode


def test_evaluation_accepts_tensor_batches(model, observations):
    metrics = evaluate_model(
        model,
        [observations[:2], observations[2:]],
        device="cpu",
    )

    assert metrics.num_samples == 5
    assert metrics.num_batches == 2


def test_evaluation_does_not_create_parameter_gradients(
    model,
    observations,
):
    evaluate_model(
        model,
        [observations],
        device="cpu",
    )

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_evaluation_rejects_empty_loader(model):
    with pytest.raises(
        ValueError,
        match="data_loader produced no batches",
    ):
        evaluate_model(model, [], device="cpu")


def test_evaluation_rejects_wrong_observation_dimension(
    model,
):
    invalid_observations = torch.zeros(5, 10)

    with pytest.raises(
        ValueError,
        match="Expected observation dimension 12",
    ):
        evaluate_model(
            model,
            [invalid_observations],
            device="cpu",
        )


@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5],
)
def test_evaluation_rejects_invalid_seed(
    model,
    observations,
    seed,
):
    with pytest.raises(
        (TypeError, ValueError),
        match="seed",
    ):
        evaluate_model(
            model,
            [observations],
            device="cpu",
            seed=seed,
        )


@pytest.mark.parametrize(
    "num_samples",
    [0, -1, 1.5, True],
)
def test_evaluation_rejects_invalid_posterior_sample_count(
    model,
    observations,
    num_samples,
):
    with pytest.raises(
        ValueError,
        match="num_posterior_samples",
    ):
        evaluate_model(
            model,
            [observations],
            device="cpu",
            num_posterior_samples=num_samples,
        )


def test_information_metrics_match_manual_calculation(
    model,
    observations,
):
    with torch.no_grad():
        probabilities = (
            model.recognition.component_probs(observations).double()
        )
        aggregate = probabilities.mean(dim=0)

        prior = torch.softmax(
            model.generative.codebook.logits.detach().double(),
            dim=0,
        )

        tiny = torch.finfo(torch.float64).tiny

        aggregate_entropy = -(
            aggregate * aggregate.clamp_min(tiny).log()
        ).sum()

        conditional_entropy = -(
            probabilities
            * probabilities.clamp_min(tiny).log()
        ).sum(dim=-1).mean()

        expected_mutual_information = (
            aggregate_entropy - conditional_entropy
        ).clamp_min(0.0)

        expected_kl = (
            aggregate
            * (
                aggregate.clamp_min(tiny).log()
                - prior.clamp_min(tiny).log()
            )
        ).sum().clamp_min(0.0)

    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
    )

    assert metrics.mutual_information_x_k_nats == pytest.approx(
        expected_mutual_information.item(),
        abs=1e-7,
    )

    assert metrics.aggregate_posterior_prior_kl_nats == pytest.approx(
        expected_kl.item(),
        abs=1e-7,
    )

    assert metrics.mutual_information_x_k_nats >= 0.0
    assert metrics.aggregate_posterior_prior_kl_nats >= 0.0


def test_old_validation_metrics_can_be_loaded(
    model,
    observations,
):
    """Old checkpoints without newer optional diagnostics remain compatible."""
    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
    )

    old_payload = asdict(metrics)

    optional_fields = (
        "mutual_information_x_k_nats",
        "aggregate_posterior_prior_kl_nats",
        "recognition_posterior_mean_rms",
        "recognition_within_component_variance_mean",
        "recognition_between_observation_variance_mean",
        "recognition_total_posterior_variance_mean",
        "recognition_within_component_variance_by_component",
        "recognition_between_observation_variance_by_component",
        "recognition_total_posterior_variance_by_component",
        "codebook_mean_rms",
        "recognition_posterior_weighted_within_component_variance_mean",
        "recognition_posterior_weighted_between_observation_variance_mean",
        "recognition_posterior_weighted_between_component_variance_mean",
        "recognition_posterior_weighted_conditional_variance_mean",
        "recognition_marginal_posterior_variance_mean",
        "recognition_component_mean_vectors",
        "recognition_global_mean_vector",
        "recognition_soft_commitment_mse_per_dimension",
        "recognition_soft_commitment_contribution_by_component",
        "recognition_conditional_gaussian_kl_nats",
        "recognition_conditional_gaussian_kl_nats_per_dimension",
        "recognition_conditional_gaussian_kl_contribution_by_component",
        "recognition_conditional_gaussian_kl_mean_nats",
        "recognition_conditional_gaussian_kl_variance_nats",
        "recognition_conditional_gaussian_kl_mean_nats_per_dimension",
        "recognition_conditional_gaussian_kl_variance_nats_per_dimension",
        "recognition_conditional_gaussian_kl_mean_contribution_by_component",
        "recognition_conditional_gaussian_kl_variance_contribution_by_component",
    )

    for field in optional_fields:
        old_payload.pop(field)

    restored = evaluation_metrics.ValidationMetrics(**old_payload)

    # Information diagnostics have explicit backward-compatible derivations.
    assert restored.mutual_information_x_k_nats == pytest.approx(
        metrics.aggregate_posterior_entropy_nats
        - metrics.mean_posterior_entropy_nats,
    )

    assert restored.aggregate_posterior_prior_kl_nats == pytest.approx(
        metrics.aggregate_posterior_prior_kl_nats,
    )

    # Optional scalar diagnostics default to None.
    optional_scalar_fields = (
        "recognition_posterior_mean_rms",
        "recognition_within_component_variance_mean",
        "recognition_between_observation_variance_mean",
        "recognition_total_posterior_variance_mean",
        "codebook_mean_rms",
        "recognition_posterior_weighted_within_component_variance_mean",
        "recognition_posterior_weighted_between_observation_variance_mean",
        "recognition_posterior_weighted_between_component_variance_mean",
        "recognition_posterior_weighted_conditional_variance_mean",
        "recognition_marginal_posterior_variance_mean",
        "recognition_soft_commitment_mse_per_dimension",
        "recognition_conditional_gaussian_kl_nats",
        "recognition_conditional_gaussian_kl_nats_per_dimension",
        "recognition_conditional_gaussian_kl_mean_nats",
        "recognition_conditional_gaussian_kl_variance_nats",
        "recognition_conditional_gaussian_kl_mean_nats_per_dimension",
        "recognition_conditional_gaussian_kl_variance_nats_per_dimension",
    )

    for field in optional_scalar_fields:
        assert getattr(restored, field) is None

    # Optional vector diagnostics default to empty tuples.
    optional_vector_fields = (
        "recognition_within_component_variance_by_component",
        "recognition_between_observation_variance_by_component",
        "recognition_total_posterior_variance_by_component",
        "recognition_component_mean_vectors",
        "recognition_global_mean_vector",
        "recognition_soft_commitment_contribution_by_component",
        "recognition_conditional_gaussian_kl_contribution_by_component",
        "recognition_conditional_gaussian_kl_mean_contribution_by_component",
        "recognition_conditional_gaussian_kl_variance_contribution_by_component",
    )

    for field in optional_vector_fields:
        assert getattr(restored, field) == ()


def test_posterior_variance_decomposition_matches_manual_calculation(
    model,
    observations,
):
    with torch.no_grad():
        logits, means, variances = model.recognition(observations)

        weights = torch.softmax(logits, dim=-1).double()
        means = means.double()
        variances = variances.double()

        mass = weights.sum(dim=0).unsqueeze(-1)

        posterior_mean = (
            weights.unsqueeze(-1) * means
        ).sum(dim=0) / mass

        within = (
            weights.unsqueeze(-1) * variances
        ).sum(dim=0) / mass

        between = (
            (
                weights.unsqueeze(-1) * means.square()
            ).sum(dim=0) / mass
            - posterior_mean.square()
        ).clamp_min(0.0)

        total = within + between

        aggregate = weights.mean(dim=0)

        global_mean = (
            aggregate.unsqueeze(-1) * posterior_mean
        ).sum(dim=0)

        within_q = (
            aggregate * within.mean(dim=-1)
        ).sum()

        between_observations_q = (
            aggregate * between.mean(dim=-1)
        ).sum()

        between_components_q = (
            aggregate
            * (posterior_mean - global_mean).square().mean(dim=-1)
        ).sum()

        conditional_variance_q = (
            within_q + between_observations_q
        )

        marginal_variance_q = (
            conditional_variance_q + between_components_q
        )

        # Independent calculation from the global second moment.
        direct_marginal_variance = (
            (
                weights.unsqueeze(-1)
                * (means.square() + variances)
            ).sum()
            / (observations.shape[0] * model.latent_dim)
            - global_mean.square().mean()
        )

        mean_rms = torch.sqrt(
            (
                weights.unsqueeze(-1) * means.square()
            ).sum()
            / (observations.shape[0] * model.latent_dim)
        )

    metrics = evaluate_model(
        model,
        [observations[:3], observations[3:]],
        device="cpu",
    )

    assert metrics.recognition_posterior_mean_rms == pytest.approx(
        mean_rms.item(),
        rel=1e-6,
    )

    assert metrics.recognition_within_component_variance_mean == pytest.approx(
        within.mean().item(),
        rel=1e-6,
    )

    assert metrics.recognition_between_observation_variance_mean == pytest.approx(
        between.mean().item(),
        rel=1e-6,
    )

    assert metrics.recognition_total_posterior_variance_mean == pytest.approx(
        total.mean().item(),
        rel=1e-6,
    )

    assert sum(
        metrics.recognition_within_component_variance_by_component
    ) / model.num_components == pytest.approx(
        within.mean(dim=-1).mean().item()
    )

    assert metrics.codebook_mean_rms is not None

    assert (
        metrics.recognition_posterior_weighted_within_component_variance_mean
        == pytest.approx(within_q.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_posterior_weighted_between_observation_variance_mean
        == pytest.approx(between_observations_q.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_posterior_weighted_between_component_variance_mean
        == pytest.approx(between_components_q.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_posterior_weighted_conditional_variance_mean
        == pytest.approx(conditional_variance_q.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_marginal_posterior_variance_mean
        == pytest.approx(marginal_variance_q.item(), rel=1e-6)
    )

    assert marginal_variance_q.item() == pytest.approx(
        direct_marginal_variance.item(),
        rel=1e-6,
    )

    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_component_mean_vectors,
            dtype=torch.float64,
        ),
        posterior_mean,
    )

    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_global_mean_vector,
            dtype=torch.float64,
        ),
        global_mean,
    )


def test_recognition_regularizer_diagnostics_match_manual_calculation(
    model,
    observations,
):
    with torch.no_grad():
        logits, posterior_means, posterior_variances = (
            model.recognition(observations)
        )

        responsibilities = torch.softmax(logits, dim=-1).double()
        means = posterior_means.double()
        variances = posterior_variances.double()

        codebook = model.generative.codebook
        codebook_means = codebook.means.detach().double()
        codebook_variances = codebook.variances.detach().double()

        difference = means - codebook_means.unsqueeze(0)
        codebook_variance = codebook_variances.unsqueeze(0)

        # ---------------------------------------------------------
        # Soft commitment: responsibility-weighted mean mismatch
        # ---------------------------------------------------------
        commitment_per_component = difference.square().mean(dim=-1)

        expected_commitment_by_component = (
            responsibilities * commitment_per_component
        ).mean(dim=0)

        expected_commitment = expected_commitment_by_component.sum()

        # ---------------------------------------------------------
        # Analytic conditional Gaussian KL
        # ---------------------------------------------------------
        # Mean contribution:
        # 0.5 * sum_j (m_j - mu_j)^2 / s_j
        kl_mean_per_component = 0.5 * (
            difference.square() / codebook_variance
        ).sum(dim=-1)

        # Variance contribution:
        # 0.5 * sum_j [log(s_j / v_j) + v_j / s_j - 1]
        kl_variance_per_component = 0.5 * (
            torch.log(codebook_variance / variances)
            + variances / codebook_variance
            - 1.0
        ).sum(dim=-1)

        expected_kl_mean_by_component = (
            responsibilities * kl_mean_per_component
        ).mean(dim=0)

        expected_kl_variance_by_component = (
            responsibilities * kl_variance_per_component
        ).mean(dim=0)

        expected_kl_mean = expected_kl_mean_by_component.sum()
        expected_kl_variance = expected_kl_variance_by_component.sum()

        expected_kl_by_component = (
            expected_kl_mean_by_component
            + expected_kl_variance_by_component
        )

        expected_kl = expected_kl_mean + expected_kl_variance

    metrics = evaluate_model(
        model,
        [observations[:3], observations[3:]],
        device="cpu",
    )

    # -------------------------------------------------------------
    # Soft commitment
    # -------------------------------------------------------------
    assert (
        metrics.recognition_soft_commitment_mse_per_dimension
        == pytest.approx(expected_commitment.item(), rel=1e-6)
    )

    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_soft_commitment_contribution_by_component,
            dtype=torch.float64,
        ),
        expected_commitment_by_component,
    )

    assert sum(
        metrics.recognition_soft_commitment_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_soft_commitment_mse_per_dimension,
        rel=1e-6,
    )

    # -------------------------------------------------------------
    # Conditional Gaussian KL: mean and variance contributions
    # -------------------------------------------------------------
    assert (
        metrics.recognition_conditional_gaussian_kl_mean_nats
        == pytest.approx(expected_kl_mean.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_conditional_gaussian_kl_variance_nats
        == pytest.approx(expected_kl_variance.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_conditional_gaussian_kl_nats
        == pytest.approx(expected_kl.item(), rel=1e-6)
    )

    assert (
        metrics.recognition_conditional_gaussian_kl_nats_per_dimension
        == pytest.approx(
            expected_kl.item() / model.latent_dim,
            rel=1e-6,
        )
    )

    assert (
        metrics.recognition_conditional_gaussian_kl_mean_nats_per_dimension
        == pytest.approx(
            expected_kl_mean.item() / model.latent_dim,
            rel=1e-6,
        )
    )

    assert (
        metrics.recognition_conditional_gaussian_kl_variance_nats_per_dimension
        == pytest.approx(
            expected_kl_variance.item() / model.latent_dim,
            rel=1e-6,
        )
    )

    assert metrics.recognition_conditional_gaussian_kl_mean_nats >= 0.0
    assert metrics.recognition_conditional_gaussian_kl_variance_nats >= 0.0

    # -------------------------------------------------------------
    # Per-component contribution checks
    # -------------------------------------------------------------
    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_conditional_gaussian_kl_mean_contribution_by_component,
            dtype=torch.float64,
        ),
        expected_kl_mean_by_component,
    )

    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_conditional_gaussian_kl_variance_contribution_by_component,
            dtype=torch.float64,
        ),
        expected_kl_variance_by_component,
    )

    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_conditional_gaussian_kl_contribution_by_component,
            dtype=torch.float64,
        ),
        expected_kl_by_component,
    )

    assert sum(
        metrics.recognition_conditional_gaussian_kl_mean_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_conditional_gaussian_kl_mean_nats,
        rel=1e-6,
    )

    assert sum(
        metrics.recognition_conditional_gaussian_kl_variance_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_conditional_gaussian_kl_variance_nats,
        rel=1e-6,
    )

    assert sum(
        metrics.recognition_conditional_gaussian_kl_contribution_by_component
    ) == pytest.approx(
        metrics.recognition_conditional_gaussian_kl_nats,
        rel=1e-6,
    )

    # The component-wise KL must equal the sum of its two parts.
    torch.testing.assert_close(
        torch.tensor(
            metrics.recognition_conditional_gaussian_kl_contribution_by_component,
            dtype=torch.float64,
        ),
        torch.tensor(
            metrics.recognition_conditional_gaussian_kl_mean_contribution_by_component,
            dtype=torch.float64,
        )
        + torch.tensor(
            metrics.recognition_conditional_gaussian_kl_variance_contribution_by_component,
            dtype=torch.float64,
        ),
    )


def test_spatial_validation_metrics_count_all_latent_sites():
    torch.manual_seed(41)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    observations = torch.randint(0, 2, (2, 784)).float()
    labels = torch.zeros(2, dtype=torch.long)

    metrics = evaluate_model(
        model,
        [(observations, labels)],
        device="cpu",
        seed=19,
        num_posterior_samples=1,
        wake_codebook_estimator="analytic",
    )

    assert metrics.num_samples == 2
    assert len(metrics.hard_component_counts) == 49
    assert sum(metrics.hard_component_counts) == 2 * 49
    assert 0 < metrics.hard_components_used <= 49
    assert metrics.hard_component_utilization == pytest.approx(
        metrics.hard_components_used / 49
    )
    assert len(metrics.aggregate_posterior_probs) == 49
    assert sum(metrics.aggregate_posterior_probs) == pytest.approx(1.0)
    assert 0.0 <= metrics.mutual_information_x_k_nats
    assert metrics.aggregate_posterior_entropy_nats >= 0.0



def test_pixelcnn_validation_uses_sampled_prior_marginals(monkeypatch):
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

    def balanced_prior_sample(num_samples, *, generator=None):
        sample_indices = torch.arange(
            num_samples,
            device=model.generative.codebook.means.device,
        )
        position_indices = torch.arange(
            49,
            device=model.generative.codebook.means.device,
        )
        return (sample_indices.unsqueeze(1) + position_indices).remainder(49)

    monkeypatch.setattr(
        model.generative.spatial_prior,
        "sample",
        balanced_prior_sample,
    )
    observations = torch.randint(0, 2, (2, 784)).float()

    metrics = evaluate_model(
        model,
        [observations],
        device="cpu",
        seed=19,
        num_posterior_samples=1,
    )

    assert metrics.prior_marginal_estimation_samples == 256
    assert metrics.categorical_prior_nll > 0.0
    assert len(metrics.prior_probs) == 49
    torch.testing.assert_close(
        torch.tensor(metrics.prior_probs),
        torch.full((49,), 1.0 / 49),
        atol=1e-7,
        rtol=1e-6,
    )
    assert metrics.prior_perplexity == pytest.approx(49.0, rel=0.005)
