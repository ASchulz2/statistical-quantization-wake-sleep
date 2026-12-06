from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def conditional_codebook_kl(
    model: WakeSleepModel,
    observations: Tensor,
) -> Tensor:
    """Compute E_x E_q(k|x)[KL(q(z|x,k) || p_eta(z|k))].

    The generative codebook is treated as a fixed reference distribution.
    Gradients flow only through the recognition model.

    Args:
        model: Combined generative and recognition model.
        observations: Real observations with shape (batch_size, observation_dim).

    Returns:
        Scalar batch-mean conditional Gaussian KL in nats.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    logits, posterior_means, posterior_variances = (
        model.recognition(observations)
    )

    codebook = model.generative.codebook

    # q_phi(k | x): retain gradients through the recognition model.
    component_probabilities = torch.softmax(logits, dim=-1)

    # p_eta(z | k): use the codebook as a fixed reference distribution.
    codebook_means = codebook.means.detach().unsqueeze(0)
    codebook_variances = codebook.variances.detach().unsqueeze(0)

    # Diagonal Gaussian KL decomposition.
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

    # Protect against tiny negative values from floating-point roundoff.
    variance_kl = (
        variance_kl_per_dimension.clamp_min(0.0).sum(dim=-1)
    )

    kl_per_component = mean_kl + variance_kl

    # Average over components using q_phi(k | x), then over observations.
    return (
        component_probabilities * kl_per_component
    ).sum(dim=-1).mean()


def soft_commitment_mse(
    model: WakeSleepModel,
    observations: Tensor,
) -> Tensor:
    """Compute posterior-weighted recognition-to-codebook mean MSE.

    Computes:

        E_x [sum_k q_phi(k | x)
             * mean_j (m_phi(x,k,j) - mu_k,j)^2]

    The codebook means are treated as fixed reference values.
    Gradients flow only through the recognition model.

    Args:
        model: Combined generative and recognition model.
        observations: Real observations with shape (batch_size, observation_dim).

    Returns:
        Scalar batch-mean commitment MSE.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    logits, posterior_means, _ = model.recognition(observations)

    component_probabilities = torch.softmax(logits, dim=-1)

    codebook_means = (
        model.generative.codebook.means.detach().unsqueeze(0)
    )

    mean_difference = posterior_means - codebook_means

    commitment_per_component = mean_difference.square().mean(dim=-1)

    return (
        component_probabilities * commitment_per_component
    ).sum(dim=-1).mean()


def categorical_prior_kl(
    model: WakeSleepModel,
    observations: Tensor,
) -> Tensor:
    """Compute E_x[KL(q_phi(k|x) || p_pi(k))].

    The generative categorical prior is treated as a fixed reference.
    Gradients flow only through the recognition model.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    logits, _, _ = model.recognition(observations)

    log_posterior = torch.log_softmax(logits, dim=-1)
    posterior_probabilities = log_posterior.exp()

    log_prior = (
        model.generative.codebook.log_prior_probs.detach().unsqueeze(0)
    )

    kl_per_observation = (
        posterior_probabilities
        * (log_posterior - log_prior)
    ).sum(dim=-1)

    return kl_per_observation.mean()


def standard_normal_kl(
    model: WakeSleepModel,
    observations: Tensor,
) -> Tensor:
    """Compute E_x E_q(k|x)[KL(q(z|x,k) || N(0,I))].

    Gradients flow only through the recognition model.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    logits, posterior_means, posterior_variances = (
        model.recognition(observations)
    )

    component_probabilities = torch.softmax(logits, dim=-1)

    kl_per_component = 0.5 * (
        posterior_means.square()
        + posterior_variances
        - posterior_variances.log()
        - 1.0
    ).sum(dim=-1)

    return (
        component_probabilities * kl_per_component
    ).sum(dim=-1).mean()