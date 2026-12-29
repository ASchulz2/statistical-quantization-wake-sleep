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
    moment_matching_mean_mse: Tensor
    moment_matching_variance_mse: Tensor
    diagnostics: SleepBatchDiagnostics
    shared_gaussian_posterior_nll: Tensor | None = None

    @property
    def total(self) -> Tensor:
        """Return the unweighted sum of the two base Sleep likelihood terms.

        Moment-matching terms remain separate so the trainer can apply their
        configured outer and variance weights without changing this API.
        """
        total = (
            self.categorical_posterior_nll
            + self.conditional_gaussian_posterior_nll
        )
        if self.shared_gaussian_posterior_nll is not None:
            total = total + self.shared_gaussian_posterior_nll
        return total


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
    if model.categorical_prior == "pixelcnn":
        raise ValueError(
            "Stratified component sampling is not defined for the PixelCNN prior."
        )

    codebook = model.generative.codebook
    num_components = codebook.num_components
    device = codebook.means.device

    num_positions = model.num_latent_positions
    num_assignments = batch_size * num_positions

    if num_assignments >= num_components:
        counts = torch.full(
            (num_components,),
            num_assignments // num_components,
            dtype=torch.long,
            device=device,
        )
        remainder = num_assignments % num_components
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
        proposal_probs = counts.to(dtype=codebook.means.dtype) / num_assignments
        importance_weights = (
            codebook.prior_probs.detach()[component_indices]
            / proposal_probs[component_indices]
        )
    else:
        component_indices = torch.randperm(
            num_components,
            device=device,
            generator=generator,
        )[:num_assignments]
        importance_weights = (
            num_components * codebook.prior_probs.detach()[component_indices]
        )

    latent_vectors = codebook.sample_given_components(
        component_indices,
        generator=generator,
    )
    if model.codebook_structure == "spatial":
        component_indices = component_indices.reshape(
            batch_size, num_positions
        )
        latent_vectors = latent_vectors.reshape(
            batch_size, num_positions, model.latent_dim
        )
        importance_weights = importance_weights.reshape(
            batch_size, num_positions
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


def _sleep_moment_matching_terms(
    model: WakeSleepModel,
    component_indices: Tensor,
    posterior_means: Tensor,
    posterior_variances: Tensor,
    codebook_means: Tensor,
    codebook_variances: Tensor,
    *,
    component_sampling: SleepComponentSampling,
) -> tuple[Tensor, Tensor]:
    """Match recovered batch moments to the generator codebook.

    Absent components contribute zero. Standard factorized sampling uses
    inclusion probabilities 1 - (1 - pi_k)**A; stratified sampling uses
    its uniform-subset inclusion probability when A < M. Thus missing
    components are corrected without renormalizing the observed subset.
    PixelCNN instead uses empirical assignment frequencies.
    """
    indices = component_indices.reshape(-1)
    counts = torch.bincount(indices, minlength=model.num_components)
    active = counts > 0
    safe_counts = counts.clamp_min(1).to(dtype=posterior_means.dtype)

    first_moments = posterior_means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, posterior_means)
    second_moments = (
        posterior_variances + posterior_means.square()
    )
    second_moments = posterior_means.new_zeros(
        (model.num_components, model.latent_dim)
    ).index_add(0, indices, second_moments)

    recovered_means = first_moments / safe_counts.unsqueeze(-1)
    recovered_variances = (
        second_moments / safe_counts.unsqueeze(-1)
        - recovered_means.square()
    ).clamp_min(torch.finfo(posterior_means.dtype).tiny)

    target_means = codebook_means.detach().to(
        device=posterior_means.device,
        dtype=posterior_means.dtype,
    )
    target_variances = codebook_variances.detach().to(
        device=posterior_variances.device,
        dtype=posterior_variances.dtype,
    )

    if model.categorical_prior == "pixelcnn":
        # Pooling across the spatial map estimates the empirical marginal
        # component frequencies for the shared codebook.
        component_weights = counts.to(dtype=posterior_means.dtype)
        component_weights = component_weights / component_weights.sum()
    else:
        prior_probs = model.generative.codebook.prior_probs.detach().to(
            device=posterior_means.device,
            dtype=torch.float64,
        )
        num_assignments = indices.numel()
        if component_sampling == "stratified":
            if num_assignments < model.num_components:
                # The sampler selects a uniform subset without replacement.
                component_weights = prior_probs * (
                    model.num_components / num_assignments
                )
            else:
                # Every component is present in the balanced design.
                component_weights = prior_probs
        else:
            # Standard prior sampling includes component k with probability
            # 1 - (1 - pi_k)**A. Horvitz-Thompson weights recover the
            # full prior-weighted sum when a component is represented.
            inclusion_probs = -torch.expm1(
                num_assignments * torch.log1p(-prior_probs)
            )
            component_weights = prior_probs / inclusion_probs.clamp_min(
                torch.finfo(prior_probs.dtype).tiny
            )

        component_weights = component_weights.to(
            dtype=posterior_means.dtype
        )
        component_weights = component_weights * active.to(
            dtype=component_weights.dtype
        )

    mean_squared_error = (
        recovered_means - target_means
    ).square().sum(dim=-1)
    variance_squared_error = (
        recovered_variances - target_variances
    ).square().sum(dim=-1)

    return (
        (component_weights * mean_squared_error).sum(),
        (component_weights * variance_squared_error).sum(),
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
        shared_latents = None
        if component_sampling == "standard":
            if model.shared_latent_enabled:
                (
                    shared_latents,
                    component_indices,
                    latent_vectors,
                    observations,
                ) = model.sample_prior_joint(
                    batch_size,
                    generator=generator,
                )
            else:
                component_indices, latent_vectors, observations = model.sample_prior(
                    batch_size,
                    generator=generator,
                )
            importance_weights = torch.ones(
                component_indices.shape,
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

    # Share one recognition context and conditional forward pass between
    # both Sleep terms and diagnostics.
    if model.shared_latent_enabled:
        context = model.recognition.encode_shared_context(observations)
        posterior_parameters = (
            model.recognition.conditional_parameters_from_context(
                context,
                shared_latents,
            )
        )
        shared_gaussian_posterior_nll = -(
            model.recognition.shared_log_prob_from_context(
                context,
                shared_latents,
            ).mean()
        )
    else:
        posterior_parameters = model.recognition(observations)
        shared_gaussian_posterior_nll = None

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

    if model.codebook_structure == "spatial":
        weights = importance_weights.to(dtype=log_component.dtype)
        categorical_nll = -(weights * log_component).sum(dim=-1).mean()
        gaussian_nll = -(weights * log_latent).sum(dim=-1).mean()
        diagnostic_indices = component_indices.reshape(-1)
    elif component_sampling == "standard":
        categorical_nll = -log_component.mean()
        gaussian_nll = -log_latent.mean()
        diagnostic_indices = component_indices.reshape(-1)
    else:
        weights = importance_weights.to(dtype=log_component.dtype)
        categorical_nll = -(weights * log_component).mean()
        gaussian_nll = -(weights * log_latent).mean()
        diagnostic_indices = component_indices.reshape(-1)

    actual_batch_size = diagnostic_indices.numel()
    component_counts = torch.bincount(
        diagnostic_indices,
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

    _, posterior_means, posterior_variances = posterior_parameters
    if model.codebook_structure == "spatial":
        selection = component_indices.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, 1, model.latent_dim
        )
        selected_means = posterior_means.gather(
            dim=2,
            index=selection,
        ).squeeze(2).reshape(-1, model.latent_dim)
        selected_variances = posterior_variances.gather(
            dim=2,
            index=selection,
        ).squeeze(2).reshape(-1, model.latent_dim)
    else:
        rows = torch.arange(
            observations.shape[0], device=observations.device
        )
        selected_means = posterior_means[rows, component_indices]
        selected_variances = posterior_variances[rows, component_indices]

    moment_matching_mean_mse, moment_matching_variance_mse = (
        _sleep_moment_matching_terms(
            model,
            diagnostic_indices,
            selected_means,
            selected_variances,
            codebook_means,
            codebook_variances,
            component_sampling=component_sampling,
        )
    )

    diagnostics = SleepBatchDiagnostics(
        component_indices=diagnostic_indices.detach(),
        posterior_means=selected_means.detach(),
        posterior_variances=selected_variances.detach(),
        codebook_means=codebook_means,
        codebook_variances=codebook_variances,
        component_coverage=component_coverage,
        importance_weight_ess_fraction=ess_fraction,
    )

    return SleepObjectiveTerms(
        categorical_posterior_nll=categorical_nll,
        conditional_gaussian_posterior_nll=gaussian_nll,
        moment_matching_mean_mse=moment_matching_mean_mse,
        moment_matching_variance_mse=moment_matching_variance_mse,
        diagnostics=diagnostics,
        shared_gaussian_posterior_nll=shared_gaussian_posterior_nll,
    )


def sleep_objective(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
    *,
    component_sampling: SleepComponentSampling = "standard",
) -> Tensor:
    """Compute the base Sleep likelihood objective; preserve the existing API.

    The trainer composes the optional moment-matching penalty using the
    configured Sleep objective weights.
    """
    return sleep_objective_terms(
        model,
        batch_size,
        generator=generator,
        component_sampling=component_sampling,
    ).total
