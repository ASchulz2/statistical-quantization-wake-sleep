from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from statistical_wake_sleep.models.codebook import StatisticalCodebook


class OnlineCodebookMomentUpdater:
    """Track exponentially decayed responsibility-weighted posterior moments.

    The updater maintains decayed sums of r_k, r_k m_k, and
    r_k (s_k^2 + m_k^2) over mini-batches. Their ratios give the component
    means and diagonal variances of the aggregate recognition posterior.
    """

    STATE_VERSION = 1

    def __init__(
        self,
        *,
        decay: float = 0.99,
        min_effective_mass: float = 1.0,
        reference_batch_size: int = 128,
        variance_epsilon: float = 1e-4,
    ) -> None:
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not math.isfinite(decay)
            or not 0.0 <= decay < 1.0
        ):
            raise ValueError("decay must be finite and in [0, 1).")
        if (
            isinstance(min_effective_mass, bool)
            or not isinstance(min_effective_mass, (int, float))
            or not math.isfinite(min_effective_mass)
            or min_effective_mass <= 0.0
        ):
            raise ValueError("min_effective_mass must be positive and finite.")
        if (
            isinstance(reference_batch_size, bool)
            or not isinstance(reference_batch_size, int)
            or reference_batch_size <= 0
        ):
            raise ValueError("reference_batch_size must be a positive integer.")
        if (
            isinstance(variance_epsilon, bool)
            or not isinstance(variance_epsilon, (int, float))
            or not math.isfinite(variance_epsilon)
            or variance_epsilon <= 0.0
        ):
            raise ValueError("variance_epsilon must be positive and finite.")

        self.decay = float(decay)
        self.min_effective_mass = float(min_effective_mass)
        self.reference_batch_size = reference_batch_size
        self.variance_epsilon = float(variance_epsilon)

        self.num_updates = 0
        self._mass_ema: Tensor | None = None
        self._first_moment_ema: Tensor | None = None
        self._second_moment_ema: Tensor | None = None

    @torch.no_grad()
    def update(
        self,
        codebook: StatisticalCodebook,
        responsibilities: Tensor,
        posterior_means: Tensor,
        posterior_variances: Tensor,
    ) -> Tensor:
        """Update the codebook from one recognition-posterior mini-batch.

        responsibilities has shape (B, ..., M); posterior means and variances
        have shape (B, ..., M, d). For recognition-posterior updates,
        responsibilities are the full soft probabilities q_phi(k | x), not
        sampled or argmax assignments. Any additional assignment axes, such
        as a spatial grid, are flattened before computing component sufficient
        statistics. Returns a Boolean mask of updated components.
        """
        if responsibilities.ndim < 2:
            raise ValueError("responsibilities must have shape (B, ..., M).")
        if responsibilities.shape[0] == 0:
            raise ValueError("At least one observation is required.")

        num_components = responsibilities.shape[-1]
        expected_shape = (
            *responsibilities.shape,
            codebook.latent_dim,
        )
        if num_components != codebook.num_components:
            raise ValueError("Responsibilities have the wrong component count.")
        if posterior_means.shape != expected_shape:
            raise ValueError(f"posterior_means must have shape {expected_shape}.")
        if posterior_variances.shape != expected_shape:
            raise ValueError(
                f"posterior_variances must have shape {expected_shape}."
            )

        inputs = (responsibilities, posterior_means, posterior_variances)
        if not all(torch.is_floating_point(value) for value in inputs):
            raise TypeError("Posterior statistics must be floating-point tensors.")

        device = codebook.means.device
        weights, means, variances = (
            value.detach().to(device=device, dtype=torch.float64)
            for value in inputs
        )
        weights = weights.reshape(-1, codebook.num_components)
        means = means.reshape(
            -1, codebook.num_components, codebook.latent_dim
        )
        variances = variances.reshape(
            -1, codebook.num_components, codebook.latent_dim
        )
        batch_size = weights.shape[0]

        if not all(
            torch.isfinite(value).all()
            for value in (weights, means, variances)
        ):
            raise ValueError("Posterior statistics must contain only finite values.")
        if torch.any(weights < 0.0):
            raise ValueError("Responsibilities must be nonnegative.")
        if torch.any(variances <= 0.0):
            raise ValueError("Posterior variances must be positive.")

        row_sums = weights.sum(dim=-1)
        if not torch.allclose(
            row_sums,
            torch.ones_like(row_sums),
            rtol=1e-4,
            atol=1e-5,
        ):
            raise ValueError("Each responsibility row must sum to one.")

        # Accumulate decayed sufficient-statistic sums. Their ratios give
        # component moments, while the responsibility sum is directly
        # interpretable as effective assignment mass in the EMA window.
        batch_mass = weights.sum(dim=0)
        batch_first = (weights.unsqueeze(-1) * means).sum(dim=0)
        batch_second = (
            weights.unsqueeze(-1) * (variances + means.square())
        ).sum(dim=0)

        # Decay is specified per reference batch. A smaller final batch
        # therefore has proportionally less influence on the EMA.
        batch_decay = self.decay ** (
            batch_size / self.reference_batch_size
        )

        if self._mass_ema is None:
            self._mass_ema = batch_mass.clone()
            self._first_moment_ema = batch_first.clone()
            self._second_moment_ema = batch_second.clone()
        else:
            if (
                self._first_moment_ema is None
                or self._second_moment_ema is None
            ):
                raise RuntimeError("Online moment state is incomplete.")

            self._mass_ema.mul_(batch_decay).add_(batch_mass)
            self._first_moment_ema.mul_(batch_decay).add_(batch_first)
            self._second_moment_ema.mul_(batch_decay).add_(batch_second)

        self.num_updates += 1

        # The decayed responsibility sum is the effective component mass.
        effective_mass = self._mass_ema
        safe_mass = self._mass_ema.clamp_min(
            torch.finfo(torch.float64).tiny
        )

        component_means = self._first_moment_ema / safe_mass.unsqueeze(-1)
        component_second_moments = (
            self._second_moment_ema / safe_mass.unsqueeze(-1)
        )
        component_variances = (
            component_second_moments - component_means.square()
        ).clamp_min(0.0)

        update_mask = effective_mass >= self.min_effective_mass
        if not torch.any(update_mask):
            return update_mask

        target_variances = component_variances.clamp_min(
            codebook.variance_floor + self.variance_epsilon
        )
        variance_delta = target_variances - codebook.variance_floor
        raw_variances = variance_delta + torch.log(
            -torch.expm1(-variance_delta)
        )

        updated_means = component_means.to(
            device=codebook.means.device,
            dtype=codebook.means.dtype,
        )
        updated_raw_variances = raw_variances.to(
            device=codebook.raw_variances.device,
            dtype=codebook.raw_variances.dtype,
        )

        codebook.means.copy_(
            torch.where(update_mask.unsqueeze(-1), updated_means, codebook.means)
        )
        codebook.raw_variances.copy_(
            torch.where(
                update_mask.unsqueeze(-1),
                updated_raw_variances,
                codebook.raw_variances,
            )
        )

        return update_mask

    def state_dict(self) -> dict[str, Any]:
        """Return weights-only-compatible state for exact checkpoint recovery."""
        return {
            "version": self.STATE_VERSION,
            "decay": self.decay,
            "min_effective_mass": self.min_effective_mass,
            "reference_batch_size": self.reference_batch_size,
            "variance_epsilon": self.variance_epsilon,
            "num_updates": self.num_updates,
            "mass_ema": (
                None if self._mass_ema is None else self._mass_ema.detach().cpu().clone()
            ),
            "first_moment_ema": (
                None
                if self._first_moment_ema is None
                else self._first_moment_ema.detach().cpu().clone()
            ),
            "second_moment_ema": (
                None
                if self._second_moment_ema is None
                else self._second_moment_ema.detach().cpu().clone()
            ),
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
        codebook: StatisticalCodebook,
    ) -> None:
        """Restore updater state after validating configuration and shapes."""
        if not isinstance(state, dict):
            raise TypeError("Online moment state must be a dictionary.")

        expected_config = {
            "version": self.STATE_VERSION,
            "decay": self.decay,
            "min_effective_mass": self.min_effective_mass,
            "reference_batch_size": self.reference_batch_size,
            "variance_epsilon": self.variance_epsilon,
        }
        for key, expected in expected_config.items():
            if state.get(key) != expected:
                raise ValueError(
                    f"Online moment checkpoint setting '{key}' differs."
                )

        num_updates = state.get("num_updates")
        if (
            isinstance(num_updates, bool)
            or not isinstance(num_updates, int)
            or num_updates < 0
        ):
            raise ValueError("Invalid online moment update count.")

        values = [
            state.get("mass_ema"),
            state.get("first_moment_ema"),
            state.get("second_moment_ema"),
        ]
        if num_updates == 0:
            if any(value is not None for value in values):
                raise ValueError("Uninitialized online moment state is inconsistent.")
            self._mass_ema = None
            self._first_moment_ema = None
            self._second_moment_ema = None
            self.num_updates = 0
            return

        if any(not isinstance(value, Tensor) for value in values):
            raise ValueError("Initialized online moment state is incomplete.")

        mass, first, second = values
        if mass.shape != (codebook.num_components,):
            raise ValueError("Online moment mass has an incompatible shape.")
        expected_shape = (codebook.num_components, codebook.latent_dim)
        if first.shape != expected_shape:
            raise ValueError("Online first moment has an incompatible shape.")
        if second.shape != expected_shape:
            raise ValueError("Online second moment has an incompatible shape.")
        if not all(torch.isfinite(value).all() for value in values):
            raise ValueError("Online moment state must contain finite values.")
        if torch.any(mass < 0.0):
            raise ValueError("Online moment mass must be nonnegative.")

        device = codebook.means.device
        self._mass_ema = mass.detach().to(device=device, dtype=torch.float64).clone()
        self._first_moment_ema = first.detach().to(
            device=device,
            dtype=torch.float64,
        ).clone()
        self._second_moment_ema = second.detach().to(
            device=device,
            dtype=torch.float64,
        ).clone()
        self.num_updates = num_updates
