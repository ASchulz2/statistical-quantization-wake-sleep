
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives.wake import (
    expected_codebook_log_prob,
)


@dataclass(frozen=True)
class ValidationMetrics:
    """Validation metrics for a Wake-Sleep model."""

    num_samples: int
    num_batches: int
    posterior_samples_per_observation: int

    validation_wake_loss: float
    reconstruction_nll: float

    mean_posterior_entropy_nats: float
    aggregate_posterior_entropy_nats: float
    aggregate_posterior_perplexity: float

    hard_components_used: int
    hard_component_utilization: float
    hard_component_counts: tuple[int, ...]

    aggregate_posterior_probs: tuple[float, ...]

    prior_entropy_nats: float
    prior_perplexity: float
    prior_probs: tuple[float, ...]

    codebook_variance_min: float
    codebook_variance_mean: float
    codebook_variance_max: float

    mutual_information_x_k_nats: float | None = None
    aggregate_posterior_prior_kl_nats: float | None = None

    recognition_posterior_mean_rms: float | None = None

    recognition_within_component_variance_mean: float | None = None
    recognition_between_observation_variance_mean: float | None = None
    recognition_total_posterior_variance_mean: float | None = None

    recognition_within_component_variance_by_component: tuple[
        float, ...
    ] = ()
    recognition_between_observation_variance_by_component: tuple[
        float, ...
    ] = ()
    recognition_total_posterior_variance_by_component: tuple[
        float, ...
    ] = ()

    codebook_mean_rms: float | None = None

    # Posterior-mass-weighted variance decomposition.
    recognition_posterior_weighted_within_component_variance_mean: (
        float | None
    ) = None
    recognition_posterior_weighted_between_observation_variance_mean: (
        float | None
    ) = None
    recognition_posterior_weighted_between_component_variance_mean: (
        float | None
    ) = None
    recognition_posterior_weighted_conditional_variance_mean: (
        float | None
    ) = None
    recognition_marginal_posterior_variance_mean: float | None = None

    # Aggregate recognition means, ordered by component and latent dimension.
    recognition_component_mean_vectors: tuple[
        tuple[float, ...], ...
    ] = ()
    recognition_global_mean_vector: tuple[float, ...] = ()

    # Recognition-to-codebook distribution mismatch.
    recognition_soft_commitment_mse_per_dimension: float | None = None
    recognition_soft_commitment_contribution_by_component: tuple[
        float, ...
    ] = ()

    recognition_conditional_gaussian_kl_nats: float | None = None
    recognition_conditional_gaussian_kl_nats_per_dimension: float | None = None
    recognition_conditional_gaussian_kl_contribution_by_component: tuple[
        float, ...
    ] = ()

    # Decomposition of conditional Gaussian KL.
    recognition_conditional_gaussian_kl_mean_nats: float | None = None
    recognition_conditional_gaussian_kl_variance_nats: float | None = None

    recognition_conditional_gaussian_kl_mean_nats_per_dimension: (
        float | None
    ) = None
    recognition_conditional_gaussian_kl_variance_nats_per_dimension: (
        float | None
    ) = None

    recognition_conditional_gaussian_kl_mean_contribution_by_component: (
        tuple[float, ...]
    ) = ()
    recognition_conditional_gaussian_kl_variance_contribution_by_component: (
        tuple[float, ...]
    ) = ()

    # Autoregressive categorical-prior diagnostics. Appended to preserve
    # the positional constructor order of all previous validation fields.
    categorical_prior_nll: float = 0.0
    prior_marginal_estimation_samples: int = 0

    # Position-resolved categorical diagnostics. The position axis follows
    # row-major raster order for the convolutional spatial latent grid.
    hard_component_counts_by_position: tuple[tuple[int, ...], ...] = ()
    aggregate_posterior_probs_by_position: tuple[
        tuple[float, ...], ...
    ] = ()
    prior_probs_by_position: tuple[tuple[float, ...], ...] = ()
    aggregate_posterior_entropy_by_position_nats: tuple[float, ...] = ()
    mean_posterior_entropy_by_position_nats: tuple[float, ...] = ()
    prior_entropy_by_position_nats: tuple[float, ...] = ()
    mutual_information_by_position_nats: tuple[float, ...] = ()
    aggregate_posterior_prior_kl_by_position_nats: tuple[float, ...] = ()
    hard_components_used_by_position: tuple[int, ...] = ()

    # Average recognition posterior mean at each spatial position.
    recognition_posterior_mean_vectors_by_position: tuple[
        tuple[float, ...], ...
    ] = ()

    # Component-conditioned recognition means [position, component, latent_dim].
    recognition_component_mean_vectors_by_position: tuple[
        tuple[tuple[float, ...], ...], ...
    ] = ()

    # Posterior-mass-weighted variance decomposition by position/component.
    recognition_within_component_variance_by_position_component: tuple[
        tuple[tuple[float, ...], ...], ...
    ] = ()
    recognition_between_observation_variance_by_position_component: tuple[
        tuple[tuple[float, ...], ...], ...
    ] = ()
    recognition_total_posterior_variance_by_position_component: tuple[
        tuple[tuple[float, ...], ...], ...
    ] = ()

    shared_latent_prior_nll: float = 0.0
    shared_gaussian_posterior_nll: float = 0.0

    def __post_init__(self) -> None:
        """Derive information metrics when loading older validation histories."""
        if self.mutual_information_x_k_nats is None:
            mutual_information = max(
                0.0,
                self.aggregate_posterior_entropy_nats
                - self.mean_posterior_entropy_nats,
            )
            object.__setattr__(
                self,
                "mutual_information_x_k_nats",
                mutual_information,
            )

        if self.aggregate_posterior_prior_kl_nats is None:
            kl_divergence = 0.0

            for posterior, prior in zip(
                self.aggregate_posterior_probs,
                self.prior_probs,
                strict=True,
            ):
                if posterior <= 0.0:
                    continue

                if prior <= 0.0:
                    kl_divergence = math.inf
                    break

                kl_divergence += posterior * math.log(posterior / prior)

            object.__setattr__(
                self,
                "aggregate_posterior_prior_kl_nats",
                max(0.0, kl_divergence),
            )


def _prepare_observations(
    batch: object,
    observation_dim: int,
    device: torch.device,
) -> Tensor:
    """Extract, flatten, and transfer observations from a loader batch."""
    if isinstance(batch, Tensor):
        observations = batch
    elif (
        isinstance(batch, (tuple, list))
        and len(batch) > 0
        and isinstance(batch[0], Tensor)
    ):
        observations = batch[0]
    else:
        raise TypeError(
            "A batch must be a tensor or a tuple/list whose first "
            "element is an observation tensor."
        )

    if observations.ndim < 2:
        raise ValueError("Observations must include a batch dimension.")

    if observations.shape[0] == 0:
        raise ValueError("Observation batches must not be empty.")

    observations = observations.to(
        device=device,
        dtype=torch.float32,
    )
    observations = observations.flatten(start_dim=1)

    if observations.shape[1] != observation_dim:
        raise ValueError(
            f"Expected observation dimension {observation_dim}, "
            f"received {observations.shape[1]}."
        )

    return observations


def _entropy(probabilities: Tensor) -> Tensor:
    """Calculate categorical entropy in nats along the last dimension."""
    tiny = torch.finfo(probabilities.dtype).tiny

    return -(
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1)


def evaluate_model(
    model: WakeSleepModel,
    data_loader: Iterable[object],
    device: torch.device | str | None = None,
    seed: int = 42,
    num_posterior_samples: int = 1,
    wake_codebook_estimator: Literal[
        "sampled", "posterior", "analytic", "disabled"
    ] = "sampled",
) -> ValidationMetrics:
    """Evaluate validation diagnostics without modifying model parameters.

    Validation Wake loss and reconstruction NLL use Monte Carlo samples
    from q_phi(k, z | x).

    Categorical, variance, commitment, and Gaussian KL diagnostics are
    calculated directly from the recognition distributions.

    The conditional Gaussian KL is decomposed into:
        - a variance-normalized mean mismatch;
        - a covariance mismatch.

    The model's original training/evaluation mode is restored afterward.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be nonnegative.")

    if (
        isinstance(num_posterior_samples, bool)
        or not isinstance(num_posterior_samples, int)
        or num_posterior_samples <= 0
    ):
        raise ValueError(
            "num_posterior_samples must be a positive integer."
        )

    if wake_codebook_estimator not in (
        "sampled",
        "posterior",
        "analytic",
        "disabled",
    ):
        raise ValueError(
            "wake_codebook_estimator must be "
            "'sampled', 'posterior', 'analytic', or 'disabled'."
        )

    model_parameter = next(model.parameters(), None)
    if model_parameter is None:
        raise ValueError("The model must have at least one parameter.")

    model_device = model_parameter.device
    evaluation_device = (
        model_device if device is None else torch.device(device)
    )

    if evaluation_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA evaluation was requested but CUDA is unavailable."
            )

        if evaluation_device.index is None:
            evaluation_device = torch.device(
                "cuda",
                torch.cuda.current_device(),
            )

    if evaluation_device != model_device:
        raise ValueError(
            f"Model is on {model_device}, but evaluation device is "
            f"{evaluation_device}. Move the model to the requested device first."
        )

    generator = torch.Generator(device=evaluation_device)
    generator.manual_seed(seed)

    num_components = model.generative.num_components
    latent_dim = model.generative.latent_dim
    observation_dim = model.generative.observation_dim

    codebook = model.generative.codebook

    # The codebook is a fixed reference distribution during evaluation.
    codebook_means = codebook.means.detach().to(
        device=evaluation_device,
        dtype=torch.float64,
    )
    codebook_variances = codebook.variances.detach().to(
        device=evaluation_device,
        dtype=torch.float64,
    )
    codebook_log_variances = codebook_variances.log()

    # Running scalar metrics.
    total_wake_loss = 0.0
    total_reconstruction_nll = 0.0
    total_categorical_prior_nll = 0.0
    total_shared_latent_prior_nll = 0.0
    total_shared_gaussian_posterior_nll = 0.0
    total_posterior_entropy = 0.0
    total_posterior_entropy_by_position = torch.zeros(
        model.num_latent_positions,
        device=evaluation_device,
        dtype=torch.float64,
    )

    # Running categorical and Gaussian sufficient statistics.
    posterior_probability_sum = torch.zeros(
        num_components,
        device=evaluation_device,
        dtype=torch.float64,
    )
    posterior_probability_sum_by_position = torch.zeros(
        model.num_latent_positions,
        num_components,
        device=evaluation_device,
        dtype=torch.float64,
    )

    posterior_first_moment = torch.zeros(
        num_components,
        latent_dim,
        device=evaluation_device,
        dtype=torch.float64,
    )

    posterior_squared_mean_moment = torch.zeros_like(
        posterior_first_moment
    )

    posterior_conditional_variance = torch.zeros_like(
        posterior_first_moment
    )

    posterior_mean_sum_by_position = torch.zeros(
        model.num_latent_positions,
        latent_dim,
        device=evaluation_device,
        dtype=torch.float64,
    )
    # Accumulate q(k | x, position) times the recognition mean for each
    # position/component pair before dividing by its total posterior mass.
    # Sufficient statistics for the law of total variance at each
    # position/component pair: E[var(z | x, k)] and E[mean(z | x, k)^2].
    posterior_mean_sum_by_position_component = torch.zeros(
        model.num_latent_positions,
        num_components,
        latent_dim,
        device=evaluation_device,
        dtype=torch.float64,
    )
    posterior_squared_mean_sum_by_position_component = torch.zeros_like(
        posterior_mean_sum_by_position_component
    )
    posterior_conditional_variance_sum_by_position_component = (
        torch.zeros_like(posterior_mean_sum_by_position_component)
    )

    hard_component_counts = torch.zeros(
        num_components,
        device=evaluation_device,
        dtype=torch.long,
    )
    hard_component_counts_by_position = torch.zeros(
        model.num_latent_positions,
        num_components,
        device=evaluation_device,
        dtype=torch.long,
    )

    # Running recognition-to-codebook mismatch contributions.
    soft_commitment_component_sum = torch.zeros(
        num_components,
        device=evaluation_device,
        dtype=torch.float64,
    )

    conditional_gaussian_kl_mean_component_sum = torch.zeros_like(
        soft_commitment_component_sum
    )

    conditional_gaussian_kl_variance_component_sum = torch.zeros_like(
        soft_commitment_component_sum
    )

    num_samples = 0
    num_assignments = 0
    num_batches = 0
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            for batch in data_loader:
                observations = _prepare_observations(
                    batch,
                    observation_dim,
                    evaluation_device,
                )
                batch_size = observations.shape[0]

                shared_context = None
                shared_latents = None
                if model.shared_latent_enabled:
                    shared_context = model.recognition.encode_shared_context(
                        observations
                    )
                    shared_latents = (
                        model.recognition.sample_shared_from_context(
                            shared_context,
                            generator=generator,
                        )
                    )
                    logits, posterior_means, posterior_variances = (
                        model.recognition.conditional_parameters_from_context(
                            shared_context,
                            shared_latents,
                        )
                    )
                    shared_prior_log_prob = (
                        model.generative.shared_latent_prior.log_prob(
                            shared_latents
                        )
                    )
                    shared_posterior_log_prob = (
                        model.recognition.shared_log_prob_from_context(
                            shared_context,
                            shared_latents,
                        )
                    )
                else:
                    logits, posterior_means, posterior_variances = (
                        model.recognition(observations)
                    )
                    shared_prior_log_prob = None
                    shared_posterior_log_prob = None

                probabilities = torch.softmax(
                    logits,
                    dim=-1,
                ).to(dtype=torch.float64)
                probabilities_by_position = probabilities.reshape(
                    batch_size,
                    model.num_latent_positions,
                    num_components,
                )
                posterior_probability_sum_by_position += (
                    probabilities_by_position.sum(dim=0)
                )
                component_probabilities = probabilities_by_position.reshape(
                    -1, num_components
                )

                means_by_position = posterior_means.reshape(
                    batch_size,
                    model.num_latent_positions,
                    num_components,
                    latent_dim,
                ).to(dtype=torch.float64)
                posterior_mean_sum_by_position += (
                    probabilities_by_position.unsqueeze(-1)
                    * means_by_position
                ).sum(dim=2).sum(dim=0)
                posterior_mean_sum_by_position_component += (
                    probabilities_by_position.unsqueeze(-1)
                    * means_by_position
                ).sum(dim=0)
                posterior_squared_mean_sum_by_position_component += (
                    probabilities_by_position.unsqueeze(-1)
                    * means_by_position.square()
                ).sum(dim=0)

                variances_by_position = posterior_variances.reshape(
                    batch_size,
                    model.num_latent_positions,
                    num_components,
                    latent_dim,
                ).to(dtype=torch.float64)
                posterior_conditional_variance_sum_by_position_component += (
                    probabilities_by_position.unsqueeze(-1)
                    * variances_by_position
                ).sum(dim=0)

                means = means_by_position.reshape(
                    -1, num_components, latent_dim
                )
                variances = variances_by_position.reshape(
                    -1, num_components, latent_dim
                )

                # -------------------------------------------------
                # Recognition-to-codebook distribution mismatch
                # -------------------------------------------------
                mean_difference = (
                    means - codebook_means.unsqueeze(0)
                )

                codebook_variance = codebook_variances.unsqueeze(0)
                codebook_log_variance = codebook_log_variances.unsqueeze(0)

                # Soft commitment: squared mean mismatch averaged over
                # latent dimensions.
                commitment_per_component = (
                    mean_difference.square().mean(dim=-1)
                )

                soft_commitment_component_sum += (
                    component_probabilities * commitment_per_component
                ).sum(dim=0)

                # Analytic diagonal-Gaussian KL:
                #
                # KL(q || p) = KL_mean + KL_variance
                #
                # Mean contribution:
                # 0.5 * sum_j (m_j - mu_j)^2 / s_j
                kl_mean_per_component = 0.5 * (
                    mean_difference.square() / codebook_variance
                ).sum(dim=-1)

                # Variance contribution:
                # 0.5 * sum_j [log(s_j / v_j) + v_j / s_j - 1]
                variance_ratio = variances / codebook_variance

                variance_kl_per_dimension = 0.5 * (
                    codebook_log_variance
                    - variances.log()
                    + variance_ratio
                    - 1.0
                )

                # The exact scalar variance KL is nonnegative.
                # Clamping only protects against tiny negative roundoff.
                kl_variance_per_component = (
                    variance_kl_per_dimension
                    .clamp_min(0.0)
                    .sum(dim=-1)
                )

                conditional_gaussian_kl_mean_component_sum += (
                    component_probabilities * kl_mean_per_component
                ).sum(dim=0)

                conditional_gaussian_kl_variance_component_sum += (
                    component_probabilities * kl_variance_per_component
                ).sum(dim=0)

                # -------------------------------------------------
                # Posterior sufficient statistics
                # -------------------------------------------------
                posterior_probability_sum += component_probabilities.sum(
                    dim=0
                )

                posterior_first_moment += (
                    component_probabilities.unsqueeze(-1) * means
                ).sum(dim=0)

                posterior_squared_mean_moment += (
                    component_probabilities.unsqueeze(-1) * means.square()
                ).sum(dim=0)

                posterior_conditional_variance += (
                    component_probabilities.unsqueeze(-1) * variances
                ).sum(dim=0)

                total_posterior_entropy += _entropy(
                    component_probabilities
                ).sum().item()
                total_posterior_entropy_by_position += _entropy(
                    probabilities_by_position
                ).sum(dim=0)

                assignments = component_probabilities.argmax(dim=-1)
                assignments_by_position = probabilities_by_position.argmax(
                    dim=-1
                )

                hard_component_counts += torch.bincount(
                    assignments,
                    minlength=num_components,
                )
                hard_component_counts_by_position += (
                    torch.nn.functional.one_hot(
                        assignments_by_position,
                        num_classes=num_components,
                    )
                    .sum(dim=0)
                )

                # -------------------------------------------------
                # Monte Carlo Wake loss and reconstruction NLL
                # -------------------------------------------------
                for posterior_sample_index in range(num_posterior_samples):
                    if (
                        model.shared_latent_enabled
                        and posterior_sample_index > 0
                    ):
                        shared_latents = (
                            model.recognition.sample_shared_from_context(
                                shared_context,
                                generator=generator,
                            )
                        )
                        (
                            sample_logits,
                            sample_posterior_means,
                            sample_posterior_variances,
                        ) = model.recognition.conditional_parameters_from_context(
                            shared_context,
                            shared_latents,
                        )
                        shared_prior_log_prob = (
                            model.generative.shared_latent_prior.log_prob(
                                shared_latents
                            )
                        )
                        shared_posterior_log_prob = (
                            model.recognition.shared_log_prob_from_context(
                                shared_context,
                                shared_latents,
                            )
                        )
                    else:
                        sample_logits = logits
                        sample_posterior_means = posterior_means
                        sample_posterior_variances = posterior_variances

                    component_indices, latent_vectors = (
                        model.recognition.sample_from_parameters(
                            sample_logits,
                            sample_posterior_means,
                            sample_posterior_variances,
                            generator=generator,
                        )
                    )

                    log_observation = model.generative.decoder.log_prob(
                        observations,
                        latent_vectors,
                        shared_latents,
                    )

                    log_prior = model.generative.log_categorical_prior(
                        component_indices,
                        shared_latents=shared_latents,
                    )
                    total_categorical_prior_nll += -log_prior.sum().item()

                    if model.shared_latent_enabled:
                        total_shared_latent_prior_nll += (
                            -shared_prior_log_prob.sum().item()
                        )
                        total_shared_gaussian_posterior_nll += (
                            -shared_posterior_log_prob.sum().item()
                        )

                    if wake_codebook_estimator == "sampled":
                        wake_log_prob = model.log_joint(
                            observations,
                            latent_vectors,
                            component_indices,
                            shared_latents=shared_latents,
                        )
                    else:
                        # The posterior estimators replace only the sampled
                        # codebook term. Both shared-latent and categorical
                        # prior contributions remain part of the joint.
                        wake_log_prob = log_prior + log_observation
                        if model.shared_latent_enabled:
                            wake_log_prob = (
                                wake_log_prob + shared_prior_log_prob
                            )

                        if wake_codebook_estimator in {"posterior", "analytic"}:
                            expected_log_codebook = (
                                expected_codebook_log_prob(
                                    codebook,
                                    torch.softmax(
                                        sample_logits,
                                        dim=-1,
                                    ),
                                    sample_posterior_means,
                                    sample_posterior_variances,
                                )
                            )
                            if model.codebook_structure == "spatial":
                                expected_log_codebook = (
                                    expected_log_codebook.sum(dim=-1)
                                )

                            wake_log_prob = (
                                wake_log_prob + expected_log_codebook
                            )

                    total_wake_loss += -wake_log_prob.sum().item()
                    total_reconstruction_nll += (
                        -log_observation.sum().item()
                    )

                num_samples += batch_size
                num_assignments += batch_size * model.num_latent_positions
                num_batches += 1

    finally:
        model.train(was_training)

    if num_batches == 0:
        raise ValueError("data_loader produced no batches.")

    # -------------------------------------------------------------
    # Aggregate posterior probabilities and component-conditioned
    # recognition moments
    # -------------------------------------------------------------
    aggregate_posterior = posterior_probability_sum / num_assignments
    aggregate_posterior_by_position = (
        posterior_probability_sum_by_position / num_samples
    )

    safe_mass = posterior_probability_sum.clamp_min(
        torch.finfo(torch.float64).tiny
    ).unsqueeze(-1)

    posterior_component_means = (
        posterior_first_moment / safe_mass
    )

    within_variance = (
        posterior_conditional_variance / safe_mass
    )

    between_variance = (
        posterior_squared_mean_moment / safe_mass
        - posterior_component_means.square()
    ).clamp_min(0.0)

    total_posterior_variance = (
        within_variance + between_variance
    )

    within_by_component = within_variance.mean(dim=-1)
    between_by_component = between_variance.mean(dim=-1)
    total_by_component = total_posterior_variance.mean(dim=-1)

    # -------------------------------------------------------------
    # Posterior-mass-weighted law of total variance
    # -------------------------------------------------------------
    posterior_weighted_within = (
        aggregate_posterior * within_by_component
    ).sum()

    posterior_weighted_between_observations = (
        aggregate_posterior * between_by_component
    ).sum()

    recognition_global_mean = (
        aggregate_posterior.unsqueeze(-1)
        * posterior_component_means
    ).sum(dim=0)

    between_component_variance_by_component = (
        posterior_component_means
        - recognition_global_mean.unsqueeze(0)
    ).square().mean(dim=-1)

    posterior_weighted_between_components = (
        aggregate_posterior
        * between_component_variance_by_component
    ).sum()

    posterior_weighted_conditional_variance = (
        posterior_weighted_within
        + posterior_weighted_between_observations
    )

    marginal_posterior_variance = (
        posterior_weighted_conditional_variance
        + posterior_weighted_between_components
    )

    # -------------------------------------------------------------
    # Recognition and codebook scale diagnostics
    # -------------------------------------------------------------
    recognition_mean_rms = torch.sqrt(
        posterior_squared_mean_moment.sum()
        / (num_assignments * latent_dim)
    )

    codebook_mean_rms = (
        codebook.means.detach()
        .to(dtype=torch.float64)
        .square()
        .mean()
        .sqrt()
    )

    # -------------------------------------------------------------
    # Recognition-to-codebook mismatch aggregates
    # -------------------------------------------------------------
    soft_commitment_by_component = (
        soft_commitment_component_sum / num_samples
    )
    soft_commitment = soft_commitment_by_component.sum()

    conditional_gaussian_kl_mean_by_component = (
        conditional_gaussian_kl_mean_component_sum / num_samples
    )
    conditional_gaussian_kl_variance_by_component = (
        conditional_gaussian_kl_variance_component_sum / num_samples
    )

    conditional_gaussian_kl_mean = (
        conditional_gaussian_kl_mean_by_component.sum()
    )
    conditional_gaussian_kl_variance = (
        conditional_gaussian_kl_variance_by_component.sum()
    )

    conditional_gaussian_kl_by_component = (
        conditional_gaussian_kl_mean_by_component
        + conditional_gaussian_kl_variance_by_component
    )

    conditional_gaussian_kl = (
        conditional_gaussian_kl_mean
        + conditional_gaussian_kl_variance
    )

    # -------------------------------------------------------------
    # Categorical information diagnostics
    # -------------------------------------------------------------
    if model.categorical_prior == "pixelcnn":
        prior_marginal_estimation_samples = 256
        prior_generator = torch.Generator(device=evaluation_device)
        prior_generator.manual_seed(seed + 104729)
        if model.shared_latent_enabled:
            prior_shared_latents = model.generative.shared_latent_prior.sample(
                prior_marginal_estimation_samples,
                device=evaluation_device,
                dtype=codebook.means.dtype,
                generator=prior_generator,
            )
        else:
            prior_shared_latents = None
        if model.shared_latent_enabled:
            prior_assignments = model.generative.sample_component_indices(
                prior_marginal_estimation_samples,
                shared_latents=prior_shared_latents,
                generator=prior_generator,
            )
        else:
            prior_assignments = model.generative.sample_component_indices(
                prior_marginal_estimation_samples,
                generator=prior_generator,
            )
        prior_assignments = prior_assignments.reshape(
            prior_marginal_estimation_samples,
            model.num_latent_positions,
        )
        prior_counts_by_position = torch.nn.functional.one_hot(
            prior_assignments,
            num_classes=num_components,
        ).sum(dim=0).to(dtype=torch.float64)
        # Jeffreys smoothing prevents accidental zero probabilities in a
        # finite Monte Carlo estimate of a full-support PixelCNN marginal.
        prior_probabilities_by_position = (
            prior_counts_by_position + 0.5
        ) / (
            prior_marginal_estimation_samples + 0.5 * num_components
        )
        prior_probabilities = prior_probabilities_by_position.mean(dim=0)
    else:
        prior_marginal_estimation_samples = 0
        prior_logits = codebook.logits.detach().to(dtype=torch.float64)
        prior_probabilities = torch.softmax(prior_logits, dim=0)
        prior_probabilities_by_position = prior_probabilities.unsqueeze(0).expand(
            model.num_latent_positions, -1
        )

    aggregate_entropy_by_position = _entropy(
        aggregate_posterior_by_position
    )
    aggregate_entropy = aggregate_entropy_by_position.mean()
    prior_entropy_by_position = _entropy(prior_probabilities_by_position)
    prior_entropy = prior_entropy_by_position.mean()

    mean_posterior_entropy_by_position = (
        total_posterior_entropy_by_position / num_samples
    )
    mean_posterior_entropy = (
        mean_posterior_entropy_by_position.mean()
    )

    # These are position-wise marginal information rewards. Their sum is
    # not the joint map mutual information when assignments are dependent
    # across spatial positions.
    mutual_information_by_position = (
        aggregate_entropy_by_position
        - mean_posterior_entropy_by_position
    ).clamp_min(0.0)
    mutual_information = mutual_information_by_position.sum()

    # Position-wise marginal mismatch. For PixelCNN these are Monte Carlo
    # estimates of p(k_l), not the joint divergence between map distributions.
    tiny = torch.finfo(torch.float64).tiny
    aggregate_posterior_prior_kl_by_position_raw = (
        aggregate_posterior_by_position
        * (
            aggregate_posterior_by_position.clamp_min(tiny).log()
            - prior_probabilities_by_position.clamp_min(tiny).log()
        )
    ).sum(dim=-1)
    aggregate_posterior_prior_kl_by_position = (
        aggregate_posterior_prior_kl_by_position_raw.clamp_min(0.0)
    )
    # Preserve the pre-existing scalar definition: sum marginal KL terms,
    # then clamp only the final aggregate against round-off.
    aggregate_posterior_prior_kl = (
        aggregate_posterior_prior_kl_by_position_raw.sum().clamp_min(0.0)
    )

    # -------------------------------------------------------------
    # Final scalar metrics
    # -------------------------------------------------------------
    hard_components_used = int(
        (hard_component_counts > 0).sum().item()
    )
    hard_components_used_by_position = (
        hard_component_counts_by_position > 0
    ).sum(dim=-1)

    position_component_mass = (
        posterior_probability_sum_by_position.unsqueeze(-1)
    )
    safe_position_component_mass = position_component_mass.clamp_min(
        torch.finfo(torch.float64).tiny
    )
    recognition_component_means_by_position = torch.where(
        position_component_mass > 0.0,
        posterior_mean_sum_by_position_component
        / safe_position_component_mass,
        torch.zeros_like(posterior_mean_sum_by_position_component),
    )
    recognition_within_component_variance_by_position_component = (
        posterior_conditional_variance_sum_by_position_component
        / safe_position_component_mass
    )
    recognition_within_component_variance_by_position_component = (
        torch.where(
            position_component_mass > 0.0,
            recognition_within_component_variance_by_position_component,
            torch.zeros_like(
                recognition_within_component_variance_by_position_component
            ),
        )
    )
    recognition_between_observation_variance_by_position_component = (
        posterior_squared_mean_sum_by_position_component
        / safe_position_component_mass
        - recognition_component_means_by_position.square()
    ).clamp_min(0.0)
    recognition_between_observation_variance_by_position_component = (
        torch.where(
            position_component_mass > 0.0,
            recognition_between_observation_variance_by_position_component,
            torch.zeros_like(
                recognition_between_observation_variance_by_position_component
            ),
        )
    )
    recognition_total_posterior_variance_by_position_component = (
        recognition_within_component_variance_by_position_component
        + recognition_between_observation_variance_by_position_component
    )

    codebook_variances = codebook.variances.detach()

    total_posterior_samples = (
        num_samples * num_posterior_samples
    )

    return ValidationMetrics(
        num_samples=num_samples,
        num_batches=num_batches,
        posterior_samples_per_observation=num_posterior_samples,
        validation_wake_loss=(
            total_wake_loss / total_posterior_samples
        ),
        reconstruction_nll=(
            total_reconstruction_nll / total_posterior_samples
        ),
        mean_posterior_entropy_nats=mean_posterior_entropy.item(),
        aggregate_posterior_entropy_nats=aggregate_entropy.item(),
        aggregate_posterior_perplexity=aggregate_entropy.exp().item(),
        hard_components_used=hard_components_used,
        hard_component_utilization=(
            hard_components_used / num_components
        ),
        hard_component_counts=tuple(
            int(value)
            for value in hard_component_counts.cpu().tolist()
        ),
        aggregate_posterior_probs=tuple(
            float(value)
            for value in aggregate_posterior.cpu().tolist()
        ),
        prior_entropy_nats=prior_entropy.item(),
        prior_perplexity=prior_entropy.exp().item(),
        prior_probs=tuple(
            float(value)
            for value in prior_probabilities.cpu().tolist()
        ),
        shared_latent_prior_nll=(
            total_shared_latent_prior_nll / total_posterior_samples
            if model.shared_latent_enabled
            else 0.0
        ),
        shared_gaussian_posterior_nll=(
            total_shared_gaussian_posterior_nll / total_posterior_samples
            if model.shared_latent_enabled
            else 0.0
        ),
        categorical_prior_nll=(
            total_categorical_prior_nll
            / (num_samples * num_posterior_samples)
        ),
        prior_marginal_estimation_samples=prior_marginal_estimation_samples,
        hard_component_counts_by_position=tuple(
            tuple(int(value) for value in row)
            for row in hard_component_counts_by_position.cpu().tolist()
        ),
        aggregate_posterior_probs_by_position=tuple(
            tuple(float(value) for value in row)
            for row in aggregate_posterior_by_position.cpu().tolist()
        ),
        prior_probs_by_position=tuple(
            tuple(float(value) for value in row)
            for row in prior_probabilities_by_position.cpu().tolist()
        ),
        aggregate_posterior_entropy_by_position_nats=tuple(
            float(value)
            for value in aggregate_entropy_by_position.cpu().tolist()
        ),
        mean_posterior_entropy_by_position_nats=tuple(
            float(value)
            for value in mean_posterior_entropy_by_position.cpu().tolist()
        ),
        prior_entropy_by_position_nats=tuple(
            float(value)
            for value in prior_entropy_by_position.cpu().tolist()
        ),
        mutual_information_by_position_nats=tuple(
            float(value)
            for value in mutual_information_by_position.cpu().tolist()
        ),
        aggregate_posterior_prior_kl_by_position_nats=tuple(
            float(value)
            for value in aggregate_posterior_prior_kl_by_position.cpu().tolist()
        ),
        hard_components_used_by_position=tuple(
            int(value)
            for value in hard_components_used_by_position.cpu().tolist()
        ),
        recognition_posterior_mean_vectors_by_position=tuple(
            tuple(float(value) for value in row)
            for row in (
                posterior_mean_sum_by_position / num_samples
            ).cpu().tolist()
        ),
        recognition_component_mean_vectors_by_position=tuple(
            tuple(
                tuple(float(value) for value in component_vector)
                for component_vector in position_vectors
            )
            for position_vectors in (
                recognition_component_means_by_position
            ).cpu().tolist()
        ),
        recognition_within_component_variance_by_position_component=tuple(
            tuple(
                tuple(float(value) for value in component_vector)
                for component_vector in position_vectors
            )
            for position_vectors in (
                recognition_within_component_variance_by_position_component
            ).cpu().tolist()
        ),
        recognition_between_observation_variance_by_position_component=tuple(
            tuple(
                tuple(float(value) for value in component_vector)
                for component_vector in position_vectors
            )
            for position_vectors in (
                recognition_between_observation_variance_by_position_component
            ).cpu().tolist()
        ),
        recognition_total_posterior_variance_by_position_component=tuple(
            tuple(
                tuple(float(value) for value in component_vector)
                for component_vector in position_vectors
            )
            for position_vectors in (
                recognition_total_posterior_variance_by_position_component
            ).cpu().tolist()
        ),
        codebook_variance_min=codebook_variances.min().item(),
        codebook_variance_mean=codebook_variances.mean().item(),
        codebook_variance_max=codebook_variances.max().item(),
        mutual_information_x_k_nats=mutual_information.item(),
        aggregate_posterior_prior_kl_nats=(
            aggregate_posterior_prior_kl.item()
        ),
        recognition_posterior_mean_rms=recognition_mean_rms.item(),
        recognition_within_component_variance_mean=(
            within_variance.mean().item()
        ),
        recognition_between_observation_variance_mean=(
            between_variance.mean().item()
        ),
        recognition_total_posterior_variance_mean=(
            total_posterior_variance.mean().item()
        ),
        recognition_within_component_variance_by_component=tuple(
            float(value)
            for value in within_by_component.cpu().tolist()
        ),
        recognition_between_observation_variance_by_component=tuple(
            float(value)
            for value in between_by_component.cpu().tolist()
        ),
        recognition_total_posterior_variance_by_component=tuple(
            float(value)
            for value in total_by_component.cpu().tolist()
        ),
        codebook_mean_rms=codebook_mean_rms.item(),
        recognition_posterior_weighted_within_component_variance_mean=(
            posterior_weighted_within.item()
        ),
        recognition_posterior_weighted_between_observation_variance_mean=(
            posterior_weighted_between_observations.item()
        ),
        recognition_posterior_weighted_between_component_variance_mean=(
            posterior_weighted_between_components.item()
        ),
        recognition_posterior_weighted_conditional_variance_mean=(
            posterior_weighted_conditional_variance.item()
        ),
        recognition_marginal_posterior_variance_mean=(
            marginal_posterior_variance.item()
        ),
        recognition_component_mean_vectors=tuple(
            tuple(float(value) for value in row)
            for row in posterior_component_means.cpu().tolist()
        ),
        recognition_global_mean_vector=tuple(
            float(value)
            for value in recognition_global_mean.cpu().tolist()
        ),
        recognition_soft_commitment_mse_per_dimension=(
            soft_commitment.item()
        ),
        recognition_soft_commitment_contribution_by_component=tuple(
            float(value)
            for value in soft_commitment_by_component.cpu().tolist()
        ),
        recognition_conditional_gaussian_kl_nats=(
            conditional_gaussian_kl.item()
        ),
        recognition_conditional_gaussian_kl_nats_per_dimension=(
            conditional_gaussian_kl.div(latent_dim).item()
        ),
        recognition_conditional_gaussian_kl_contribution_by_component=tuple(
            float(value)
            for value in conditional_gaussian_kl_by_component.cpu().tolist()
        ),
        recognition_conditional_gaussian_kl_mean_nats=(
            conditional_gaussian_kl_mean.item()
        ),
        recognition_conditional_gaussian_kl_variance_nats=(
            conditional_gaussian_kl_variance.item()
        ),
        recognition_conditional_gaussian_kl_mean_nats_per_dimension=(
            conditional_gaussian_kl_mean.div(latent_dim).item()
        ),
        recognition_conditional_gaussian_kl_variance_nats_per_dimension=(
            conditional_gaussian_kl_variance.div(latent_dim).item()
        ),
        recognition_conditional_gaussian_kl_mean_contribution_by_component=(
            tuple(
                float(value)
                for value in (
                    conditional_gaussian_kl_mean_by_component
                    .cpu()
                    .tolist()
                )
            )
        ),
        recognition_conditional_gaussian_kl_variance_contribution_by_component=(
            tuple(
                float(value)
                for value in (
                    conditional_gaussian_kl_variance_by_component
                    .cpu()
                    .tolist()
                )
            )
        ),
    )
