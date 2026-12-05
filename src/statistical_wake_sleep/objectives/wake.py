
from __future__ import annotations

import math

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.models.codebook import StatisticalCodebook


def wake_objective(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute the sampled negative joint log-density for a Wake phase.

    Optionally reuses recognition parameters computed before the Wake phase.
    """
    with torch.no_grad():
        if posterior_parameters is None:
            component_indices, latent_vectors = model.sample_posterior(
                observations,
                generator=generator,
            )
        else:
            component_indices, latent_vectors = (
                model.recognition.sample_from_parameters(
                    *posterior_parameters,
                    generator=generator,
                )
            )

    log_joint = model.log_joint(
        observations,
        latent_vectors,
        component_indices,
    )

    return -log_joint.mean()

def wake_objective_without_codebook(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute Wake loss without the Gaussian codebook log-density.

    The categorical prior and decoder likelihood remain part of the
    objective. Recognition parameters can be reused from an earlier
    posterior evaluation.
    """
    with torch.no_grad():
        if posterior_parameters is None:
            posterior_parameters = model.recognition(observations)

        logits, posterior_means, posterior_variances = posterior_parameters

        component_indices, latent_vectors = (
            model.recognition.sample_from_parameters(
                logits,
                posterior_means,
                posterior_variances,
                generator=generator,
            )
        )

    log_prior = model.generative.codebook.log_prior(component_indices)

    log_observation = model.generative.decoder.log_prob(
        observations,
        latent_vectors,
    )

    return -(log_prior + log_observation).mean()

def expected_codebook_log_prob(
    codebook: StatisticalCodebook,
    responsibilities: Tensor,
    posterior_means: Tensor,
    posterior_variances: Tensor,
) -> Tensor:
    """Compute E_q(k,z|x)[log p_eta(z|k)] for each observation.

    The recognition statistics are treated as fixed targets. The returned
    tensor has shape (batch_size,), and gradients flow only through the
    generative codebook parameters.
    """
    if responsibilities.ndim != 2:
        raise ValueError("responsibilities must have shape (B, M).")

    batch_size, num_components = responsibilities.shape

    if batch_size == 0:
        raise ValueError("At least one observation is required.")

    if num_components != codebook.num_components:
        raise ValueError("Responsibilities have the wrong component count.")

    expected_shape = (
        batch_size,
        codebook.num_components,
        codebook.latent_dim,
    )

    if posterior_means.shape != expected_shape:
        raise ValueError(f"posterior_means must have shape {expected_shape}.")

    if posterior_variances.shape != expected_shape:
        raise ValueError(
            f"posterior_variances must have shape {expected_shape}."
        )

    inputs = (responsibilities, posterior_means, posterior_variances)
    if not all(torch.is_floating_point(value) for value in inputs):
        raise TypeError("Posterior statistics must be floating-point tensors.")

    # The posterior statistics are fixed targets, not trainable parameters.
    device = codebook.means.device
    dtype = codebook.means.dtype

    responsibilities = responsibilities.detach().to(
        device=device,
        dtype=dtype,
    )
    posterior_means = posterior_means.detach().to(
        device=device,
        dtype=dtype,
    )
    posterior_variances = posterior_variances.detach().to(
        device=device,
        dtype=dtype,
    )

    if not all(torch.isfinite(value).all() for value in (
        responsibilities,
        posterior_means,
        posterior_variances,
    )):
        raise ValueError("Posterior statistics must be finite.")

    if torch.any(responsibilities < 0.0):
        raise ValueError("Responsibilities must be nonnegative.")

    if torch.any(posterior_variances <= 0.0):
        raise ValueError("Posterior variances must be positive.")

    row_sums = responsibilities.sum(dim=-1)
    if not torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        rtol=1e-4,
        atol=1e-5,
    ):
        raise ValueError("Each responsibility row must sum to one.")

    component_means = codebook.means.unsqueeze(0)
    component_variances = codebook.variances.unsqueeze(0)

    expected_squared_difference = (
        posterior_variances
        + (posterior_means - component_means).square()
    )

    component_expected_log_prob = -0.5 * (
        math.log(2.0 * math.pi)
        + torch.log(component_variances)
        + expected_squared_difference / component_variances
    ).sum(dim=-1)

    return (
        responsibilities * component_expected_log_prob
    ).sum(dim=-1)


def rao_blackwellized_wake_objective(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute a Wake objective with an analytical codebook expectation.

    Optionally reuses recognition parameters computed before the Wake phase.
    """
    with torch.no_grad():
        if posterior_parameters is None:
            posterior_parameters = model.recognition(observations)

        logits, posterior_means, posterior_variances = posterior_parameters
        responsibilities = torch.softmax(logits, dim=-1)

        component_indices, latent_vectors = (
            model.recognition.sample_from_parameters(
                logits,
                posterior_means,
                posterior_variances,
                generator=generator,
            )
        )

    log_prior = model.generative.codebook.log_prior(component_indices)
    log_observation = model.generative.decoder.log_prob(
        observations,
        latent_vectors,
    )

    expected_log_codebook = expected_codebook_log_prob(
        model.generative.codebook,
        responsibilities,
        posterior_means,
        posterior_variances,
    )

    return -(
        log_prior
        + log_observation
        + expected_log_codebook
    ).mean()
