from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SleepMomentEMAValues:
    """Scalar diagnostics derived from tracked generator and recognition moments."""

    mean_rmse: float = 0.0
    log_variance_rmse: float = 0.0
    component_coverage: float = 0.0
    recovered_within_variance: float = 0.0
    recovered_between_variance: float = 0.0


class SleepMomentEMA:
    """Diagnostic-only EMA comparing generated and recognition moments.

    For each component, the tracker accumulates counts, recovered posterior
    first and second moments, recovered within-posterior variance, and the
    corresponding generator moments. The tracker never changes model
    parameters or contributes to the optimization objective.
    """

    STATE_VERSION = 1

    def __init__(
        self,
        *,
        num_components: int,
        latent_dim: int,
        decay: float = 0.99,
        min_effective_mass: float = 1.0,
        reference_batch_size: int = 128,
    ) -> None:
        if (
            isinstance(num_components, bool)
            or not isinstance(num_components, int)
            or num_components <= 0
        ):
            raise ValueError("num_components must be a positive integer.")
        if (
            isinstance(latent_dim, bool)
            or not isinstance(latent_dim, int)
            or latent_dim <= 0
        ):
            raise ValueError("latent_dim must be a positive integer.")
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

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.decay = float(decay)
        self.min_effective_mass = float(min_effective_mass)
        self.reference_batch_size = reference_batch_size
        self.num_updates = 0

        # [mass, recovered first, recovered second, recovered within,
        #  target first, target second]. Tensors are float64.
        self._state: list[Tensor | None] = [None] * 6

    @torch.no_grad()
    def update(
        self,
        component_indices: Tensor,
        posterior_means: Tensor,
        posterior_variances: Tensor,
        codebook_means: Tensor,
        codebook_variances: Tensor,
    ) -> SleepMomentEMAValues:
        """Accumulate one generated Sleep batch and return current diagnostics."""
        if component_indices.ndim != 1 or component_indices.numel() == 0:
            raise ValueError("component_indices must be a non-empty vector.")
        if component_indices.dtype != torch.long:
            raise TypeError("component_indices must use torch.long.")

        batch_size = component_indices.shape[0]
        batch_shape = (batch_size, self.latent_dim)
        codebook_shape = (self.num_components, self.latent_dim)

        if (
            posterior_means.shape != batch_shape
            or posterior_variances.shape != batch_shape
        ):
            raise ValueError(f"Posterior moments must have shape {batch_shape}.")
        if (
            codebook_means.shape != codebook_shape
            or codebook_variances.shape != codebook_shape
        ):
            raise ValueError(f"Codebook moments must have shape {codebook_shape}.")

        device = codebook_means.device
        indices = component_indices.detach().to(device=device)
        if torch.any((indices < 0) | (indices >= self.num_components)):
            raise ValueError("component_indices contain an invalid component.")

        means, variances, target_means, target_variances = (
            value.detach().to(device=device, dtype=torch.float64)
            for value in (
                posterior_means,
                posterior_variances,
                codebook_means,
                codebook_variances,
            )
        )
        all_statistics = (means, variances, target_means, target_variances)
        if not all(torch.isfinite(value).all() for value in all_statistics):
            raise ValueError("Sleep moment statistics must be finite.")
        if torch.any(variances <= 0.0) or torch.any(target_variances <= 0.0):
            raise ValueError("Sleep moment variances must be positive.")

        counts = torch.bincount(
            indices,
            minlength=self.num_components,
        ).to(dtype=torch.float64)

        recovered_first = torch.zeros(
            codebook_shape,
            dtype=torch.float64,
            device=device,
        ).index_add_(0, indices, means)
        recovered_second = torch.zeros_like(recovered_first).index_add_(
            0,
            indices,
            variances + means.square(),
        )
        recovered_within = torch.zeros_like(recovered_first).index_add_(
            0,
            indices,
            variances,
        )

        target_first = counts.unsqueeze(-1) * target_means
        target_second = counts.unsqueeze(-1) * (
            target_variances + target_means.square()
        )
        batch_values = (
            counts,
            recovered_first,
            recovered_second,
            recovered_within,
            target_first,
            target_second,
        )

        batch_decay = self.decay ** (
            batch_size / self.reference_batch_size
        )

        if self._state[0] is None:
            self._state = [value.clone() for value in batch_values]
        else:
            if any(value is None for value in self._state):
                raise RuntimeError("Sleep moment EMA state is incomplete.")

            # Checkpoints are loaded on CPU; move state back to the model device.
            if self._state[0].device != device:
                self._state = [
                    value.to(device=device)
                    for value in self._state
                ]

            for state, current in zip(
                self._state,
                batch_values,
                strict=True,
            ):
                state.mul_(batch_decay).add_(current)

        self.num_updates += 1
        return self.values()

    @torch.no_grad()
    def values(self) -> SleepMomentEMAValues:
        """Compute moment errors and the recovered variance decomposition."""
        mass = self._state[0]
        if mass is None:
            return SleepMomentEMAValues()

        active = mass >= self.min_effective_mass
        coverage = float(active.to(torch.float64).mean().item())
        if not torch.any(active):
            return SleepMomentEMAValues(component_coverage=coverage)

        tiny = torch.finfo(torch.float64).tiny
        safe_mass = mass.clamp_min(tiny).unsqueeze(-1)

        recovered_mean = self._state[1] / safe_mass
        recovered_second = self._state[2] / safe_mass
        recovered_variance = (
            recovered_second - recovered_mean.square()
        ).clamp_min(tiny)

        target_mean = self._state[4] / safe_mass
        target_second = self._state[5] / safe_mass
        target_variance = (
            target_second - target_mean.square()
        ).clamp_min(tiny)

        active_dimensions = active.unsqueeze(-1).expand(
            -1,
            self.latent_dim,
        )
        mean_rmse = (
            (recovered_mean[active_dimensions] - target_mean[active_dimensions])
            .square()
            .mean()
            .sqrt()
        )
        log_variance_rmse = (
            (
                recovered_variance[active_dimensions].log()
                - target_variance[active_dimensions].log()
            )
            .square()
            .mean()
            .sqrt()
        )

        recovered_within = self._state[3] / safe_mass
        recovered_between = (
            recovered_variance - recovered_within
        ).clamp_min(0.0)

        return SleepMomentEMAValues(
            mean_rmse=float(mean_rmse.item()),
            log_variance_rmse=float(log_variance_rmse.item()),
            component_coverage=coverage,
            recovered_within_variance=float(
                recovered_within[active_dimensions].mean().item()
            ),
            recovered_between_variance=float(
                recovered_between[active_dimensions].mean().item()
            ),
        )

    def reset(self) -> None:
        """Clear all accumulated diagnostic state."""
        self.num_updates = 0
        self._state = [None] * 6

    def state_dict(self) -> dict[str, Any]:
        """Return a weights-only-compatible representation of the EMA state."""
        names = (
            "mass_ema",
            "recovered_first_ema",
            "recovered_second_ema",
            "recovered_within_ema",
            "target_first_ema",
            "target_second_ema",
        )
        return {
            "version": self.STATE_VERSION,
            "num_components": self.num_components,
            "latent_dim": self.latent_dim,
            "decay": self.decay,
            "min_effective_mass": self.min_effective_mass,
            "reference_batch_size": self.reference_batch_size,
            "num_updates": self.num_updates,
            **{
                name: (
                    None
                    if value is None
                    else value.detach().cpu().clone()
                )
                for name, value in zip(names, self._state, strict=True)
            },
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        """Restore validated diagnostic state from a resumable checkpoint."""
        if state is None:
            self.reset()
            return
        if not isinstance(state, dict):
            raise TypeError("Sleep diagnostic state must be a dictionary.")

        expected = {
            "version": self.STATE_VERSION,
            "num_components": self.num_components,
            "latent_dim": self.latent_dim,
            "decay": self.decay,
            "min_effective_mass": self.min_effective_mass,
            "reference_batch_size": self.reference_batch_size,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(
                    f"Sleep diagnostic checkpoint setting '{key}' differs."
                )

        updates = state.get("num_updates")
        if (
            isinstance(updates, bool)
            or not isinstance(updates, int)
            or updates < 0
        ):
            raise ValueError("Invalid Sleep diagnostic update count.")

        names = (
            "mass_ema",
            "recovered_first_ema",
            "recovered_second_ema",
            "recovered_within_ema",
            "target_first_ema",
            "target_second_ema",
        )
        values = [state.get(name) for name in names]

        if updates == 0:
            if any(value is not None for value in values):
                raise ValueError("Empty Sleep diagnostic state is inconsistent.")
            self.reset()
            return
        if any(not isinstance(value, Tensor) for value in values):
            raise ValueError("Initialized Sleep diagnostic state is incomplete.")

        expected_mass_shape = (self.num_components,)
        expected_moment_shape = (self.num_components, self.latent_dim)
        if values[0].shape != expected_mass_shape:
            raise ValueError("Sleep diagnostic mass has an incompatible shape.")
        if any(
            value.shape != expected_moment_shape
            for value in values[1:]
        ):
            raise ValueError("Sleep diagnostic moments have incompatible shapes.")
        if not all(torch.isfinite(value).all() for value in values):
            raise ValueError("Sleep diagnostic state must contain finite values.")
        if torch.any(values[0] < 0.0):
            raise ValueError("Sleep diagnostic mass must be nonnegative.")

        self._state = [
            value.detach().to(dtype=torch.float64).clone()
            for value in values
        ]
        self.num_updates = updates
