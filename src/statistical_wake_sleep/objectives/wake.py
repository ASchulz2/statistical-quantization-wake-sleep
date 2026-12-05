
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
) -> Tensor:
    """Compute the sampled negative joint log-density for a Wake phase.

    Posterior samples are generated without gradient tracking. Gradients
    therefore flow only through the generative model.
    """
    with torch.no_grad():
        component_indices, latent_vectors = model.sample_posterior(
            observations,
            generator=generator,
        )

    log_joint = model.log_joint(
        observations,
        latent_vectors,
        component_indices,
    )

    return -log_joint.mean()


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
) -> Tensor:
    """Compute a Wake objective with an analytical codebook expectation.

    The categorical prior and decoder contributions remain sampled.
    The codebook contribution is integrated analytically over
    q_phi(k, z | x), removing its posterior sampling variance.
    """
    with torch.no_grad():
        logits, posterior_means, posterior_variances = (
            model.recognition(observations)
        )
        responsibilities = torch.softmax(logits, dim=-1)

        component_indices = torch.multinomial(
            responsibilities,
            num_samples=1,
            replacement=True,
            generator=generator,
        ).squeeze(-1)

        gather_indices = component_indices[:, None, None].expand(
            -1,
            1,
            model.latent_dim,
        )

        selected_means = torch.gather(
            posterior_means,
            dim=1,
            index=gather_indices,
        ).squeeze(1)

        selected_variances = torch.gather(
            posterior_variances,
            dim=1,
            index=gather_indices,
        ).squeeze(1)

        noise = torch.randn(
            selected_means.shape,
            dtype=selected_means.dtype,
            device=selected_means.device,
            generator=generator,
        )

        latent_vectors = selected_means + (
            torch.sqrt(selected_variances) * noise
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
