
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.models.codebook import StatisticalCodebook

WakeCodebookEstimator = Literal[
    "sampled", "posterior", "analytic", "disabled"
]


@dataclass(frozen=True, slots=True)
class WakeObjectiveTerms:
    """Individual scalar contributions to the generative Wake objective."""

    decoder_nll: Tensor
    categorical_prior_nll: Tensor
    codebook_nll: Tensor
    shared_latent_prior_nll: Tensor | None = None

    @property
    def total(self) -> Tensor:
        """Return the unweighted Wake objective."""
        total = (
            self.decoder_nll
            + self.categorical_prior_nll
            + self.codebook_nll
        )
        if self.shared_latent_prior_nll is not None:
            total = total + self.shared_latent_prior_nll
        return total


def expected_codebook_log_prob(
    codebook: StatisticalCodebook,
    responsibilities: Tensor,
    posterior_means: Tensor,
    posterior_variances: Tensor,
) -> Tensor:
    """Compute E_q(k,z|x)[log p_eta(z|k)] for each observation.

    Recognition statistics are treated as fixed targets. The returned
    tensor has one value per leading assignment position. Gradients flow
    only through the generative codebook parameters.
    """
    if responsibilities.ndim < 2:
        raise ValueError("responsibilities must have shape (B, ..., M).")

    if responsibilities.shape[0] == 0:
        raise ValueError("At least one observation is required.")

    num_components = responsibilities.shape[-1]
    if num_components != codebook.num_components:
        raise ValueError("Responsibilities have the wrong component count.")

    expected_shape = (
        *responsibilities.shape,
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

    if not all(
        torch.isfinite(value).all()
        for value in (
            responsibilities,
            posterior_means,
            posterior_variances,
        )
    ):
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


def wake_objective_terms(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    codebook_estimator: WakeCodebookEstimator = "sampled",
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
    shared_latents: Tensor | None = None,
) -> WakeObjectiveTerms:
    """Compute the individual negative log-density terms for a Wake phase.

    The posterior component and latent sample are shared by the categorical
    prior and decoder terms.

    The codebook contribution can be:
        sampled:  Evaluate log p_eta(z | k) at the sampled latent.
        posterior: Take its exact expectation under q_phi(k, z | x).
        analytic: Backward-compatible alias for posterior.
        disabled: Exclude the Gaussian codebook contribution.

    Recognition statistics and samples are detached from the recognition
    model. Gradients therefore flow only through generative parameters.
    """
    if codebook_estimator not in {
        "sampled",
        "posterior",
        "analytic",
        "disabled",
    }:
        raise ValueError(
            "codebook_estimator must be 'sampled', 'posterior', "
            "'analytic', or 'disabled'."
        )

    with torch.no_grad():
        if model.shared_latent_enabled:
            if shared_latents is None:
                context = model.recognition.encode_shared_context(observations)
                shared_latents = model.recognition.sample_shared_from_context(
                    context,
                    generator=generator,
                )
                posterior_parameters = (
                    model.recognition.conditional_parameters_from_context(
                        context,
                        shared_latents,
                    )
                )
            elif posterior_parameters is None:
                posterior_parameters = model.recognition(
                    observations,
                    shared_latents=shared_latents,
                )
            shared_latents = shared_latents.detach()
        else:
            if shared_latents is not None:
                raise ValueError(
                    "shared_latents were supplied to a model without shared-latent support."
                )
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

        responsibilities = (
            torch.softmax(logits, dim=-1)
            if codebook_estimator in {"posterior", "analytic"}
            else None
        )

    codebook = model.generative.codebook

    log_prior = model.generative.log_categorical_prior(
        component_indices,
        shared_latents=shared_latents,
    )
    log_observation = model.generative.decoder.log_prob(
        observations,
        latent_vectors,
        shared_latents,
    )
    shared_latent_prior_nll = (
        -model.generative.shared_latent_prior.log_prob(shared_latents).mean()
        if model.shared_latent_enabled
        else None
    )

    if codebook_estimator == "sampled":
        log_codebook = codebook.log_prob_given_component(
            latent_vectors,
            component_indices,
        )
        if model.codebook_structure == "spatial":
            log_codebook = log_codebook.sum(dim=-1)
        codebook_nll = -log_codebook.mean()

    elif codebook_estimator in {"posterior", "analytic"}:
        assert responsibilities is not None

        expected_log_codebook = expected_codebook_log_prob(
            codebook,
            responsibilities,
            posterior_means,
            posterior_variances,
        )
        if model.codebook_structure == "spatial":
            expected_log_codebook = expected_log_codebook.sum(dim=-1)
        codebook_nll = -expected_log_codebook.mean()

    else:
        codebook_nll = observations.new_zeros(())

    return WakeObjectiveTerms(
        decoder_nll=-log_observation.mean(),
        categorical_prior_nll=-log_prior.mean(),
        codebook_nll=codebook_nll,
        shared_latent_prior_nll=shared_latent_prior_nll,
    )


def wake_objective(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute the original sampled Wake objective."""
    return wake_objective_terms(
        model,
        observations,
        generator=generator,
        codebook_estimator="sampled",
        posterior_parameters=posterior_parameters,
    ).total


def wake_objective_without_codebook(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute Wake loss without the Gaussian codebook log-density."""
    return wake_objective_terms(
        model,
        observations,
        generator=generator,
        codebook_estimator="disabled",
        posterior_parameters=posterior_parameters,
    ).total


def rao_blackwellized_wake_objective(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
    *,
    posterior_parameters: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Compute Wake loss with an analytical codebook expectation."""
    return wake_objective_terms(
        model,
        observations,
        generator=generator,
        codebook_estimator="analytic",
        posterior_parameters=posterior_parameters,
    ).total