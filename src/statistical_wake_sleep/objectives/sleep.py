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
        """Return the unweighted sum of the two Sleep loss terms."""
        return (
            self.categorical_posterior_nll
            + self.conditional_gaussian_posterior_nll
        )


def _stratified_component_batch(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Generate component-balanced samples with prior-correcting weights.

    When B >= M, each component receives floor(B/M) or ceil(B/M) samples.
    The component-specific proposal probability is n_k / B, where n_k is
    the allocated number of samples for component k. When B < M, a uniformly
    selected subset of B distinct components is used; its inclusion
    probability is B/M and the corresponding Horvitz--Thompson weight is
    M p_pi(k).
    """
    codebook = model.generative.codebook
    num_components = codebook.num_components
    device = codebook.means.device

    if batch_size >= num_components:
        counts = torch.full(
            (num_components,),
            batch_size // num_components,
            dtype=torch.long,
            device=device,
        )
        remainder = batch_size % num_components
        if remainder:
            extra_components = torch.randperm(
                num_components,
                device=device,
                generator=generator,
            )[:remainder]
            counts[extra_components] += 1

        component_indices = torch.repeat_interleave(
            torch.arange(num_components, device=device),
            counts,
        )
        proposal_probs = counts.to(dtype=codebook.means.dtype) / batch_size
        importance_weights = (
            codebook.prior_probs.detach()[component_indices]
            / proposal_probs[component_indices]
        )
    else:
        component_indices = torch.randperm(
            num_components,
            device=device,
            generator=generator,
        )[:batch_size]
        importance_weights = (
            num_components * codebook.prior_probs.detach()[component_indices]
        )

    latent_vectors = codebook.sample_given_components(
        component_indices,
        generator=generator,
    )
    observations = model.generative.decoder.sample(
        latent_vectors,
        generator=generator,
    )

    return (
        component_indices,
        latent_vectors,
        observations,
        importance_weights,
    )


def sleep_objective_terms(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
    *,
    component_sampling: SleepComponentSampling = "standard",
) -> SleepObjectiveTerms:
    """Compute Sleep losses using standard or stratified component sampling.

    In stratified mode, importance weights correct the balanced proposal back
    to the same categorical-prior-weighted Sleep objective as standard prior
    sampling. All generated samples are detached from the generative model;
    gradients flow only through the recognition network.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if component_sampling not in {"standard", "stratified"}:
        raise ValueError(
            "component_sampling must be 'standard' or 'stratified'."
        )

    with torch.no_grad():
        if component_sampling == "standard":
            component_indices, latent_vectors, observations = model.sample_prior(
                batch_size,
                generator=generator,
            )
            importance_weights = torch.ones(
                batch_size,
                dtype=latent_vectors.dtype,
                device=latent_vectors.device,
            )
        else:
            (
                component_indices,
                latent_vectors,
                observations,
                importance_weights,
            ) = _stratified_component_batch(
                model,
                batch_size,
                generator,
            )

        # Capture the generator parameters used to produce this Sleep batch.
        codebook = model.generative.codebook
        codebook_means = codebook.means.detach().clone()
        codebook_variances = codebook.variances.detach().clone()

    # Share one recognition forward pass between both Sleep terms and diagnostics.
    posterior_parameters = model.recognition(observations)
    log_component = model.recognition.log_prob_component(
        observations,
        component_indices,
        posterior_parameters=posterior_parameters,
    )
    log_latent = model.recognition.log_prob_given_component(
        observations,
        latent_vectors,
        component_indices,
        posterior_parameters=posterior_parameters,
    )

    if component_sampling == "standard":
        categorical_nll = -log_component.mean()
        gaussian_nll = -log_latent.mean()
    else:
        weights = importance_weights.to(dtype=log_component.dtype)
        categorical_nll = -(weights * log_component).mean()
        gaussian_nll = -(weights * log_latent).mean()

    actual_batch_size = component_indices.shape[0]
    component_counts = torch.bincount(
        component_indices,
        minlength=model.num_components,
    )
    component_coverage = float(
        (component_counts > 0).to(torch.float32).mean().item()
    )

    weight_sum = importance_weights.sum()
    weight_square_sum = importance_weights.square().sum()
    effective_sample_size = weight_sum.square() / weight_square_sum.clamp_min(
        torch.finfo(weight_square_sum.dtype).tiny
    )
    ess_fraction = float(
        (effective_sample_size / actual_batch_size).clamp(max=1.0).item()
    )

    rows = torch.arange(actual_batch_size, device=observations.device)
    _, posterior_means, posterior_variances = posterior_parameters
    diagnostics = SleepBatchDiagnostics(
        component_indices=component_indices.detach(),
        posterior_means=posterior_means[rows, component_indices].detach(),
        posterior_variances=posterior_variances[
            rows,
            component_indices,
        ].detach(),
        codebook_means=codebook_means,
        codebook_variances=codebook_variances,
        component_coverage=component_coverage,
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
