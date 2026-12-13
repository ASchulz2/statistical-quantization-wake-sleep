
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from statistical_wake_sleep.objectives.config import ObjectiveConfig


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for Wake-Sleep training."""

    epochs: int = 10
    learning_rate: float = 1e-3

    # Backward-compatible alias. New code should use objective_config.
    mutual_information_weight: float | None = None
    objective_config: ObjectiveConfig = ObjectiveConfig()

    wake_codebook_estimator: str = "sampled"
    codebook_update: str = "gradient"
    online_moments_decay: float = 0.99
    online_moments_min_effective_mass: float = 1.0
    online_moments_variance_epsilon: float = 1e-4
    online_moments_reference_batch_size: int = 128

    sleep_component_sampling: str = "standard"
    sleep_diagnostics_decay: float = 0.99
    sleep_diagnostics_min_effective_mass: float = 1.0
    sleep_diagnostics_reference_batch_size: int = 128

    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs <= 0
        ):
            raise ValueError("epochs must be a positive integer.")

        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a positive finite number.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer.")

        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be a non-empty string.")

        if not isinstance(self.objective_config, ObjectiveConfig):
            raise TypeError("objective_config must be an ObjectiveConfig.")

        # Resolve the legacy MI coefficient into the nested configuration.
        if self.mutual_information_weight is not None:
            try:
                legacy_weight = replace(
                    self.objective_config.recognition,
                    mutual_information_reward=self.mutual_information_weight,
                ).mutual_information_reward
            except ValueError as error:
                raise ValueError(
                    "mutual_information_weight must be nonnegative and finite."
                ) from error

            configured_weight = (
                self.objective_config.recognition.mutual_information_reward
            )

            if (
                configured_weight != 0.0
                and not math.isclose(
                    configured_weight,
                    legacy_weight,
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "mutual_information_weight conflicts with "
                    "objective_config.recognition.mutual_information_reward."
                )

            recognition_config = replace(
                self.objective_config.recognition,
                mutual_information_reward=legacy_weight,
            )
            object.__setattr__(
                self,
                "objective_config",
                replace(
                    self.objective_config,
                    recognition=recognition_config,
                ),
            )
        else:
            legacy_weight = (
                self.objective_config.recognition.mutual_information_reward
            )

        # Keep the old attribute readable for existing callers.
        object.__setattr__(
            self,
            "mutual_information_weight",
            legacy_weight,
        )

        if self.wake_codebook_estimator not in {
            "sampled",
            "posterior",
            "analytic",
            "disabled",
        }:
            raise ValueError(
                "wake_codebook_estimator must be "
                "'sampled', 'posterior', 'analytic', or 'disabled'."
            )

        if self.codebook_update not in {"gradient", "online-moments"}:
            raise ValueError(
                "codebook_update must be 'gradient' or 'online-moments'."
            )

        if (
            isinstance(self.online_moments_decay, bool)
            or not isinstance(self.online_moments_decay, (int, float))
            or not math.isfinite(self.online_moments_decay)
            or not 0.0 <= self.online_moments_decay < 1.0
        ):
            raise ValueError("online_moments_decay must be finite and in [0, 1).")

        if (
            isinstance(self.online_moments_min_effective_mass, bool)
            or not isinstance(self.online_moments_min_effective_mass, (int, float))
            or not math.isfinite(self.online_moments_min_effective_mass)
            or self.online_moments_min_effective_mass <= 0.0
        ):
            raise ValueError(
                "online_moments_min_effective_mass must be positive and finite."
            )

        if (
            isinstance(self.online_moments_variance_epsilon, bool)
            or not isinstance(self.online_moments_variance_epsilon, (int, float))
            or not math.isfinite(self.online_moments_variance_epsilon)
            or self.online_moments_variance_epsilon <= 0.0
        ):
            raise ValueError(
                "online_moments_variance_epsilon must be positive and finite."
            )

        if (
            isinstance(self.online_moments_reference_batch_size, bool)
            or not isinstance(self.online_moments_reference_batch_size, int)
            or self.online_moments_reference_batch_size <= 0
        ):
            raise ValueError(
                "online_moments_reference_batch_size must be a positive integer."
            )

        if self.sleep_component_sampling not in {"standard", "stratified"}:
            raise ValueError(
                "sleep_component_sampling must be 'standard' or 'stratified'."
            )
        if (
            isinstance(self.sleep_diagnostics_decay, bool)
            or not isinstance(self.sleep_diagnostics_decay, (int, float))
            or not math.isfinite(self.sleep_diagnostics_decay)
            or not 0.0 <= self.sleep_diagnostics_decay < 1.0
        ):
            raise ValueError("sleep_diagnostics_decay must be finite and in [0, 1).")
        if (
            isinstance(self.sleep_diagnostics_min_effective_mass, bool)
            or not isinstance(self.sleep_diagnostics_min_effective_mass, (int, float))
            or not math.isfinite(self.sleep_diagnostics_min_effective_mass)
            or self.sleep_diagnostics_min_effective_mass <= 0.0
        ):
            raise ValueError("sleep_diagnostics_min_effective_mass must be positive and finite.")
        if (
            isinstance(self.sleep_diagnostics_reference_batch_size, bool)
            or not isinstance(self.sleep_diagnostics_reference_batch_size, int)
            or self.sleep_diagnostics_reference_batch_size <= 0
        ):
            raise ValueError("sleep_diagnostics_reference_batch_size must be a positive integer.")
