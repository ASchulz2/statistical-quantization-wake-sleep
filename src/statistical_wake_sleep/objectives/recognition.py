from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.models.shared_latent import SharedLatentContext

PosteriorParameters = tuple[Tensor, Tensor, Tensor]


def _resolve_posterior_parameters(
    model: WakeSleepModel,
    observations: Tensor,
    posterior_parameters: PosteriorParameters | None,
) -> PosteriorParameters:
    """Return and validate q_phi(k, z | x) parameters for a minibatch."""
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    if posterior_parameters is None:
        posterior_parameters = model.recognition(observations)

    if (
        not isinstance(posterior_parameters, tuple)
        or len(posterior_parameters) != 3
    ):
        raise TypeError(
            "posterior_parameters must be a tuple of logits, means, and variances."
        )

    logits, posterior_means, posterior_variances = posterior_parameters
    batch_size = observations.shape[0]
    if (
        logits.ndim < 2
        or logits.shape[0] != batch_size
        or logits.shape[-1] != model.recognition.num_components
    ):
        raise ValueError(
            "logits must have shape (batch_size, ..., num_components)."
        )
    expected_gaussian_shape = (
        *logits.shape[:-1],
        model.recognition.num_components,
        model.recognition.latent_dim,
    )

    if posterior_means.shape != expected_gaussian_shape:
        raise ValueError(
            f"posterior_means must have shape {expected_gaussian_shape}."
        )
    if posterior_variances.shape != expected_gaussian_shape:
        raise ValueError(
            f"posterior_variances must have shape {expected_gaussian_shape}."
        )

    return posterior_parameters


def conditional_codebook_kl(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    posterior_parameters: PosteriorParameters | None = None,
) -> Tensor:
    """Compute E_x E_q(k|x)[KL(q(z|x,k) || p_eta(z|k))].

    The generative codebook is treated as a fixed reference distribution.
    Gradients flow only through the recognition model.

    Args:
        model: Combined generative and recognition model.
        observations: Real observations with shape (batch_size, observation_dim).
        posterior_parameters: Optional precomputed recognition logits, means,
            and variances. Supplying them avoids another recognition forward pass.

    Returns:
        Scalar batch-mean conditional Gaussian KL in nats.
    """
    logits, posterior_means, posterior_variances = (
        _resolve_posterior_parameters(
            model,
            observations,
            posterior_parameters,
        )
    )

    codebook = model.generative.codebook
    component_probabilities = torch.softmax(logits, dim=-1)

    # p_eta(z | k): use the codebook as a fixed reference distribution.
    codebook_means = codebook.means.detach().unsqueeze(0)
    codebook_variances = codebook.variances.detach().unsqueeze(0)

    mean_difference = posterior_means - codebook_means
    mean_kl = 0.5 * (
        mean_difference.square() / codebook_variances
    ).sum(dim=-1)

    variance_kl_per_dimension = 0.5 * (
        codebook_variances.log()
        - posterior_variances.log()
        + posterior_variances / codebook_variances
        - 1.0
    )
    variance_kl = variance_kl_per_dimension.clamp_min(0.0).sum(dim=-1)

    kl_per_component = mean_kl + variance_kl
    expected_kl = (
        component_probabilities * kl_per_component
    ).sum(dim=-1)
    if model.codebook_structure == "spatial":
        expected_kl = expected_kl.sum(dim=-1)
    return expected_kl.mean()


def soft_commitment_mse(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    posterior_parameters: PosteriorParameters | None = None,
) -> Tensor:
    """Compute posterior-weighted recognition-to-codebook mean MSE.

    Computes:

        E_x [sum_k q_phi(k | x)
             * mean_j (m_phi(x,k,j) - mu_k,j)^2]

    The codebook means are treated as fixed reference values. Gradients flow
    only through the recognition model.
    """
    logits, posterior_means, _ = _resolve_posterior_parameters(
        model,
        observations,
        posterior_parameters,
    )

    component_probabilities = torch.softmax(logits, dim=-1)
    codebook_means = model.generative.codebook.means.detach().unsqueeze(0)
    mean_difference = posterior_means - codebook_means
    commitment_per_component = mean_difference.square().mean(dim=-1)

    expected_commitment = (
        component_probabilities * commitment_per_component
    ).sum(dim=-1)
    if model.codebook_structure == "spatial":
        expected_commitment = expected_commitment.sum(dim=-1)
    return expected_commitment.mean()


def categorical_prior_kl(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    posterior_parameters: PosteriorParameters | None = None,
) -> Tensor:
    """Compute E_x[KL(q_phi(k|x) || p_pi(k))].

    The generative categorical prior is treated as a fixed reference.
    Gradients flow only through the recognition model.
    """
    if model.categorical_prior == "pixelcnn":
        # The exact expected KL under the factorized recognition posterior
        # requires summing over all autoregressive contexts. This optional
        # regularizer is intentionally unsupported for PixelCNN.
        return observations.new_zeros(())

    logits, _, _ = _resolve_posterior_parameters(
        model,
        observations,
        posterior_parameters,
    )

    log_posterior = torch.log_softmax(logits, dim=-1)
    posterior_probabilities = log_posterior.exp()
    log_prior = (
        model.generative.codebook.log_prior_probs.detach().unsqueeze(0)
    )

    kl_per_observation = (
        posterior_probabilities * (log_posterior - log_prior)
    ).sum(dim=-1)
    if model.codebook_structure == "spatial":
        kl_per_observation = kl_per_observation.sum(dim=-1)
    return kl_per_observation.mean()


def standard_normal_kl(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    posterior_parameters: PosteriorParameters | None = None,
) -> Tensor:
    """Compute E_x E_q(k|x)[KL(q(z|x,k) || N(0,I))].

    Gradients flow only through the recognition model.
    """
    logits, posterior_means, posterior_variances = (
        _resolve_posterior_parameters(
            model,
            observations,
            posterior_parameters,
        )
    )

    component_probabilities = torch.softmax(logits, dim=-1)
    kl_per_component = 0.5 * (
        posterior_means.square()
        + posterior_variances
        - posterior_variances.log()
        - 1.0
    ).sum(dim=-1)

    expected_kl = (
        component_probabilities * kl_per_component
    ).sum(dim=-1)
    if model.codebook_structure == "spatial":
        expected_kl = expected_kl.sum(dim=-1)
    return expected_kl.mean()


def shared_latent_kl(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    shared_context: SharedLatentContext | None = None,
) -> Tensor:
    """Compute E_x[KL(q_phi(u | x) || p_omega(u))] in nats.

    The shared prior p_omega(u) is an iid standard normal over the complete
    spatial field. The KL is summed over all spatial positions and channels,
    then averaged over observations, matching the shared-latent warm-up
    objective. Gradients flow only through the recognition model.

    Supplying a precomputed shared_context avoids a second encoder pass.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )
    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")
    if not model.shared_latent_enabled:
        raise ValueError("shared_latent_kl requires shared_latent=True.")

    if shared_context is None:
        shared_context = model.recognition.encode_shared_context(observations)
    elif not isinstance(shared_context, SharedLatentContext):
        raise TypeError("shared_context must be a SharedLatentContext instance.")

    if shared_context.mean.shape != shared_context.variance.shape:
        raise ValueError("Shared posterior mean and variance shapes must match.")
    if shared_context.mean.shape[0] != observations.shape[0]:
        raise ValueError("Shared posterior batch size must match observations.")
    if torch.any(shared_context.variance <= 0):
        raise ValueError("Shared posterior variances must be strictly positive.")

    kl_per_observation = 0.5 * (
        shared_context.mean.square()
        + shared_context.variance
        - shared_context.variance.log()
        - 1.0
    ).sum(dim=(-3, -2, -1))
    return kl_per_observation.mean()
