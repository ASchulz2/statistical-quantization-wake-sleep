
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for Wake-Sleep training."""

    epochs: int = 10
    learning_rate: float = 1e-3
    mutual_information_weight: float = 0.0
    wake_codebook_estimator: str = "sampled"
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

        if (
            isinstance(self.mutual_information_weight, bool)
            or not isinstance(self.mutual_information_weight, (int, float))
            or not math.isfinite(self.mutual_information_weight)
            or self.mutual_information_weight < 0
        ):
            raise ValueError(
                "mutual_information_weight must be a nonnegative finite number."
            )
        if self.wake_codebook_estimator not in {"sampled", "analytic"}:
            raise ValueError(
                "wake_codebook_estimator must be 'sampled' or 'analytic'."
            )
