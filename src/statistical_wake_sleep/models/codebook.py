"""Statistical Gaussian-mixture codebook."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StatisticalCodebook(nn.Module):
    """Categorical prior and component-specific diagonal Gaussian distributions.

    The model represents

        p(k) = Categorical(softmax(logits))
        p(z | k) = Normal(means[k], diag(variances[k]))

    with

        variances = variance_floor + softplus(raw_variances).

    Args:
        num_components: Number of categorical components M.
        latent_dim: Dimension d of the continuous latent variable.
        variance_floor: Strictly positive lower bound for each variance.
        initial_variance: Initial value of every component variance.
        mean_init_std: Standard deviation used to initialize component means.
    """

    def __init__(
        self,
        num_components: int,
        latent_dim: int,
        variance_floor: float = 1e-4,
        initial_variance: float = 1.0,
        mean_init_std: float = 0.05,
        learnable_prior: bool = True,
    ) -> None:
        super().__init__()

        if num_components < 1:
            raise ValueError("num_components must be positive.")
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")
        if initial_variance <= variance_floor:
            raise ValueError("initial_variance must exceed variance_floor.")
        if mean_init_std < 0:
            raise ValueError("mean_init_std cannot be negative.")
        if not isinstance(learnable_prior, bool):
            raise TypeError("learnable_prior must be a boolean.")

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.variance_floor = float(variance_floor)
        # Categorical prior p_pi(k).
        # Keep the parameter in both modes for checkpoint compatibility.
        # In uniform mode it is frozen and does not determine the prior.
        self.learnable_prior = learnable_prior
        self.logits = nn.Parameter(
            torch.zeros(num_components),
            requires_grad=learnable_prior,
        )

        # Component means mu_k.
        self.means = nn.Parameter(torch.empty(num_components, latent_dim))
        nn.init.normal_(self.means, mean=0.0, std=mean_init_std)

        # Initialize raw variances such that the effective variance equals
        # initial_variance.
        target = initial_variance - variance_floor
        raw_initial = target + math.log(-math.expm1(-target))

        self.raw_variances = nn.Parameter(
            torch.full((num_components, latent_dim), raw_initial)
        )

    @property
    def variances(self) -> torch.Tensor:
        """Return the positive component variances, shape (M, d)."""
        return self.variance_floor + F.softplus(self.raw_variances)

    @property
    def log_prior_probs(self) -> torch.Tensor:
        """Return log categorical prior probabilities, shape (M,)."""
        if self.learnable_prior:
            return F.log_softmax(self.logits, dim=0)

        return torch.full_like(
            self.logits,
            -math.log(self.num_components),
        )

    @property
    def prior_probs(self) -> torch.Tensor:
        """Return categorical prior probabilities, shape (M,)."""
        return self.log_prior_probs.exp()

    def log_prior(self, component_indices: torch.Tensor | int) -> torch.Tensor:
        """Evaluate log p_pi(k) for the supplied component indices."""
        indices = torch.as_tensor(
            component_indices,
            dtype=torch.long,
            device=self.logits.device,
        )
        return self.log_prior_probs[indices]

    def component_log_probs(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate all component log densities.

        Args:
            z: Latent samples with shape (..., d).

        Returns:
            Log densities with shape (..., M).
        """
        if z.ndim < 1 or z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent samples with final dimension {self.latent_dim}; "
                f"received shape {tuple(z.shape)}."
            )

        difference = z.unsqueeze(-2) - self.means
        variances = self.variances

        log_density = -0.5 * (
            math.log(2.0 * math.pi)
            + torch.log(variances)
            + difference.square() / variances
        )

        return log_density.sum(dim=-1)

    def log_prob_given_component(
        self,
        z: torch.Tensor,
        component_indices: torch.Tensor | int,
    ) -> torch.Tensor:
        """Evaluate log p_eta(z | k) for selected components.

        Component indices are broadcast over the leading dimensions of z.
        """
        all_log_probs = self.component_log_probs(z)

        indices = torch.as_tensor(
            component_indices,
            dtype=torch.long,
            device=all_log_probs.device,
        )

        try:
            indices = torch.broadcast_to(indices, all_log_probs.shape[:-1])
        except RuntimeError as exc:
            raise ValueError(
                "Component indices must be broadcastable to the leading "
                "dimensions of z."
            ) from exc

        return torch.gather(
            all_log_probs,
            dim=-1,
            index=indices.unsqueeze(-1),
        ).squeeze(-1)

    def mixture_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the marginal log density log p_eta,pi(z).

        Uses log-sum-exp for numerical stability.
        """
        component_log_probs = self.component_log_probs(z)
        log_prior_probs = self.log_prior_probs

        return torch.logsumexp(
            log_prior_probs + component_log_probs,
            dim=-1,
        )

    def sample_components(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample component indices from the categorical prior."""
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative.")

        if num_samples == 0:
            return torch.empty(
                0,
                dtype=torch.long,
                device=self.logits.device,
            )

        return torch.multinomial(
            self.prior_probs,
            num_samples,
            replacement=True,
            generator=generator,
        )

    def sample_given_components(
        self,
        component_indices: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw reparameterized Gaussian samples for selected components."""
        component_indices = component_indices.to(
            device=self.means.device,
            dtype=torch.long,
        )

        means = self.means[component_indices]
        variances = self.variances[component_indices]

        noise = torch.randn(
            means.shape,
            dtype=means.dtype,
            device=means.device,
            generator=generator,
        )

        return means + torch.sqrt(variances) * noise

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample component indices and corresponding latent vectors."""
        component_indices = self.sample_components(
            num_samples,
            generator=generator,
        )
        latent_vectors = self.sample_given_components(
            component_indices,
            generator=generator,
        )

        return component_indices, latent_vectors

    @torch.no_grad()
    def initialize_from_posterior_moments(
        self,
        responsibilities: torch.Tensor,
        posterior_means: torch.Tensor,
        posterior_variances: torch.Tensor,
        *,
        shrinkage_strength: float = 10.0,
        variance_epsilon: float = 1e-4,
    ) -> torch.Tensor:
        """Initialize Gaussian components by matching aggregated posterior moments.

        Args:
            responsibilities: q(k | x), shape (N, ..., M). Any spatial
                assignment axes are flattened before accumulating moments.
            posterior_means: Conditional means, shape (N, ..., M, d).
            posterior_variances: Conditional variances, shape (N, ..., M, d).
            shrinkage_strength: Global-moment pseudo-count for low-mass
                components.
            variance_epsilon: Positive variance increment above the floor.

        Returns:
            Effective component masses, shape (M,).
        """
        if responsibilities.ndim < 2:
            raise ValueError("responsibilities must have shape (N, ..., M).")

        if responsibilities.shape[0] == 0:
            raise ValueError("At least one observation is required.")

        num_components = responsibilities.shape[-1]
        if num_components != self.num_components:
            raise ValueError("Responsibilities have the wrong component count.")

        expected_shape = (
            *responsibilities.shape,
            self.latent_dim,
        )

        if posterior_means.shape != expected_shape:
            raise ValueError(
                f"posterior_means must have shape {expected_shape}."
            )

        if posterior_variances.shape != expected_shape:
            raise ValueError(
                f"posterior_variances must have shape {expected_shape}."
            )

        if not all(
            torch.is_floating_point(tensor)
            for tensor in (
                responsibilities,
                posterior_means,
                posterior_variances,
            )
        ):
            raise TypeError("All posterior inputs must be floating-point tensors.")

        if (
            not math.isfinite(shrinkage_strength)
            or shrinkage_strength < 0.0
        ):
            raise ValueError("shrinkage_strength must be finite and nonnegative.")

        if not math.isfinite(variance_epsilon) or variance_epsilon <= 0.0:
            raise ValueError("variance_epsilon must be finite and positive.")

        # Calculate sufficient statistics in float64 for numerical stability.
        weights = responsibilities.detach().to(dtype=torch.float64)
        means = posterior_means.detach().to(
            device=weights.device,
            dtype=torch.float64,
        )
        variances = posterior_variances.detach().to(
            device=weights.device,
            dtype=torch.float64,
        )
        weights = weights.reshape(-1, self.num_components)
        means = means.reshape(-1, self.num_components, self.latent_dim)
        variances = variances.reshape(
            -1, self.num_components, self.latent_dim
        )

        if not torch.isfinite(weights).all():
            raise ValueError("Responsibilities must be finite.")

        if not torch.isfinite(means).all():
            raise ValueError("Posterior means must be finite.")

        if not torch.isfinite(variances).all():
            raise ValueError("Posterior variances must be finite.")

        if torch.any(weights < 0.0):
            raise ValueError("Responsibilities must be nonnegative.")

        if torch.any(variances <= 0.0):
            raise ValueError("Posterior variances must be positive.")

        row_sums = weights.sum(dim=-1)
        expected_sums = torch.ones_like(row_sums)

        if not torch.allclose(
            row_sums,
            expected_sums,
            rtol=1e-4,
            atol=1e-5,
        ):
            raise ValueError("Each responsibility row must sum to one.")

        # Component-wise weighted first and second moments.
        weighted_first = (weights.unsqueeze(-1) * means).sum(dim=0)

        weighted_second = (
            weights.unsqueeze(-1) * (variances + means.square())
        ).sum(dim=0)

        component_mass = weights.sum(dim=0)
        total_mass = component_mass.sum()

        global_mean = weighted_first.sum(dim=0) / total_mass

        safe_mass = component_mass.clamp_min(
            torch.finfo(torch.float64).tiny
        )

        component_means = weighted_first / safe_mass.unsqueeze(-1)

        component_second = weighted_second / safe_mass.unsqueeze(-1)

        component_variances = (
            component_second - component_means.square()
        ).clamp_min(0.0)

        # Pool within-component variances, excluding between-component variation.
        pooled_component_variance = (
            component_mass.unsqueeze(-1) * component_variances
        ).sum(dim=0) / total_mass

        # Shrink low-mass components towards the global posterior moments.
        if shrinkage_strength > 0.0:
            shrinkage = shrinkage_strength / (
                component_mass + shrinkage_strength
            )
        else:
            shrinkage = torch.zeros_like(component_mass)

        initialized_means = (
            (1.0 - shrinkage.unsqueeze(-1)) * component_means
            + shrinkage.unsqueeze(-1) * global_mean
        )

        initialized_variances = (
            (1.0 - shrinkage.unsqueeze(-1)) * component_variances
            + shrinkage.unsqueeze(-1) * pooled_component_variance
        )

        initialized_variances = initialized_variances.clamp_min(
            self.variance_floor + variance_epsilon
        )

        # Convert effective variances back to the unconstrained parameters:
        # variance = variance_floor + softplus(raw_variance).
        variance_delta = initialized_variances - self.variance_floor

        raw_variances = variance_delta + torch.log(
            -torch.expm1(-variance_delta)
        )

        self.means.copy_(
            initialized_means.to(
                device=self.means.device,
                dtype=self.means.dtype,
            )
        )

        self.raw_variances.copy_(
            raw_variances.to(
                device=self.raw_variances.device,
                dtype=self.raw_variances.dtype,
            )
        )

        return component_mass.to(
            device=self.means.device,
            dtype=self.means.dtype,
        )