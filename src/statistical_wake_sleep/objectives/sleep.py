from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


SleepComponentSampling = Literal["standard", "stratified"]


@dataclass(frozen=True, slots=True)
class SleepBatchDiagnostics:
    """Detached statistics needed for generator-to-recognition diagnostics."""

    component_indices: Tensor
    posterior_means: Tensor
    posterior_variances: Tensor
    codebook_means: Tensor
    codebook_variances: Tensor
    component_coverage: float
    importance_weight_ess_fraction: float


@dataclass(frozen=True, slots=True)
class SleepObjectiveTerms:
    """Individual scalar contributions to the Sleep objective."""

    categorical_posterior_nll: Tensor
    conditional_gaussian_posterior_nll: Tensor
    diagnostics: SleepBatchDiagnostics

    @property
    def total(self) -> Tensor:
        return self.categorical_posterior_nll + self.conditional_gaussian_posterior_nll


def _stratified_component_batch(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate balanced components and importance weights for the prior mixture."""
    codebook = model.generative.codebook
    count = codebook.num_components
    device = codebook.means.device

    if batch_size >= count:
        counts = torch.full((count,), batch_size // count, dtype=torch.long, device=device)
        remainder = batch_size % count
        if remainder:
            counts[torch.randperm(count, device=device, generator=generator)[:remainder]] += 1
        indices = torch.repeat_interleave(torch.arange(count, device=device), counts)
        proposal_probs = counts.to(codebook.means.dtype) / batch_size
        weights = codebook.prior_probs.detach()[indices] / proposal_probs[indices]
    else:
        # Uniform subset without replacement; Horvitz--Thompson correction.
        indices = torch.randperm(count, device=device, generator=generator)[:batch_size]
        weights = count * codebook.prior_probs.detach()[indices]

    latent = codebook.sample_given_components(indices, generator=generator)
    observations = model.generative.decoder.sample(latent, generator=generator)
    return indices, latent, observations, weights


def sleep_objective_terms(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
    *,
    component_sampling: SleepComponentSampling = "standard",
) -> SleepObjectiveTerms:
    """Compute Sleep losses; stratified mode unbiasedly targets the prior mixture."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if component_sampling not in {"standard", "stratified"}:
        raise ValueError("component_sampling must be 'standard' or 'stratified'.")

    with torch.no_grad():
        if component_sampling == "standard":
            indices, latent, observations = model.sample_prior(
                batch_size,
                generator=generator,
            )
            weights = torch.ones(batch_size, dtype=latent.dtype, device=latent.device)
        else:
            indices, latent, observations, weights = _stratified_component_batch(
                model,
                batch_size,
                generator,
            )

        codebook = model.generative.codebook
        target_means = codebook.means.detach().clone()
        target_variances = codebook.variances.detach().clone()

    posterior_parameters = model.recognition(observations)
    log_component = model.recognition.log_prob_component(
        observations,
        indices,
        posterior_parameters=posterior_parameters,
    )
    log_latent = model.recognition.log_prob_given_component(
        observations,
        latent,
        indices,
        posterior_parameters=posterior_parameters,
    )

    if component_sampling == "standard":
        categorical_nll = -log_component.mean()
        gaussian_nll = -log_latent.mean()
    else:
        weights = weights.to(dtype=log_component.dtype)
        categorical_nll = -(weights * log_component).mean()
        gaussian_nll = -(weights * log_latent).mean()

    actual_batch_size = indices.shape[0]
    counts = torch.bincount(indices, minlength=model.num_components)
    coverage = float((counts > 0).float().mean().item())
    ess = weights.sum().square() / weights.square().sum().clamp_min(
        torch.finfo(weights.dtype).tiny
    )
    ess_fraction = float((ess / actual_batch_size).clamp(max=1.0).item())

    rows = torch.arange(actual_batch_size, device=observations.device)
    _, means, variances = posterior_parameters
    diagnostics = SleepBatchDiagnostics(
        component_indices=indices.detach(),
        posterior_means=means[rows, indices].detach(),
        posterior_variances=variances[rows, indices].detach(),
        codebook_means=target_means,
        codebook_variances=target_variances,
        component_coverage=coverage,
        importance_weight_ess_fraction=ess_fraction,
    )

    return SleepObjectiveTerms(
        categorical_posterior_nll=categorical_nll,
        conditional_gaussian_posterior_nll=gaussian_nll,
        diagnostics=diagnostics,
    )


def sleep_objective(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
    *,
    component_sampling: SleepComponentSampling = "standard",
) -> Tensor:
    """Compute the scalar Sleep objective; preserves the existing API."""
    return sleep_objective_terms(
        model,
        batch_size,
        generator=generator,
        component_sampling=component_sampling,
    ).total
