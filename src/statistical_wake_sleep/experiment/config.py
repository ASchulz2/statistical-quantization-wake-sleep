
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CategoricalPrior = Literal["learned", "uniform"]

InitializationMode = Literal[
    "random",
    "stage1",
    "pixel-bias",
    "recognition-only",
    "posterior-codebook",
    "stage2-checkpoint",
]

WakeCodebookEstimator = Literal["sampled", "analytic"]


@dataclass(frozen=True, slots=True)
class ExperimentSettings:
    """Fixed architectural and dataset settings for an experiment."""

    dataset: str = "MNIST"
    data_dir: Path = Path("data")
    seed: int = 42
    batch_size: int = 128
    validation_fraction: float = 0.2
    num_workers: int = 0

    num_components: int = 32
    latent_dim: int = 2
    observation_dim: int = 784

    learning_rate: float = 1e-3
    decoder_hidden_dims: tuple[int, ...] = (256, 512)
    recognition_hidden_dims: tuple[int, ...] = (512, 256)
    num_posterior_samples: int = 2

    download: bool = True

    def __post_init__(self) -> None:
        if self.dataset != "MNIST":
            raise ValueError("Only MNIST is currently supported.")

        for name in (
            "seed",
            "batch_size",
            "num_components",
            "latent_dim",
            "observation_dim",
            "num_posterior_samples",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if isinstance(self.num_workers, bool) or self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative.")

        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one.")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        if not self.decoder_hidden_dims or not self.recognition_hidden_dims:
            raise ValueError("Hidden dimensions must not be empty.")

        if any(width <= 0 for width in (
            *self.decoder_hidden_dims,
            *self.recognition_hidden_dims,
        )):
            raise ValueError("All hidden dimensions must be positive.")


@dataclass(frozen=True, slots=True)
class ExperimentOptions:
    """User-selectable options for an experiment run."""

    epochs: int = 10
    resume: bool = False
    restart: bool = False

    categorical_prior: CategoricalPrior = "learned"
    mutual_information_weight: float = 0.0

    initialization: InitializationMode = "random"
    codebook_warmup_checkpoint: Path = Path(
        "checkpoints/mnist_ws_seed42_mi_0p5_init_recognition_only/"
        "best_mutual_information.pt"
    )
    codebook_shrinkage_strength: float = 10.0

    wake_codebook_estimator: WakeCodebookEstimator = "sampled"
    stage2_checkpoint: Path = Path(
        "checkpoints/mnist_ws_seed42_mi_0p5_init_posterior_codebook/"
        "best_mutual_information.pt"
    )

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer.")

        if self.resume and self.restart:
            raise ValueError("resume and restart are mutually exclusive.")

        if self.categorical_prior not in {"learned", "uniform"}:
            raise ValueError("Invalid categorical_prior.")

        if (
            not math.isfinite(self.mutual_information_weight)
            or self.mutual_information_weight < 0
        ):
            raise ValueError(
                "mutual_information_weight must be finite and nonnegative."
            )

        if self.initialization not in {
            "random",
            "stage1",
            "pixel-bias",
            "recognition-only",
            "posterior-codebook",
            "stage2-checkpoint",
        }:
            raise ValueError("Invalid initialization mode.")

        if (
            not math.isfinite(self.codebook_shrinkage_strength)
            or self.codebook_shrinkage_strength < 0
        ):
            raise ValueError(
                "codebook_shrinkage_strength must be finite and nonnegative."
            )

        if self.wake_codebook_estimator not in {"sampled", "analytic"}:
            raise ValueError("Invalid Wake codebook estimator.")

        if self.initialization in {
            "posterior-codebook",
            "stage2-checkpoint",
        }:
            if self.categorical_prior != "learned":
                raise ValueError(
                    "This initialization requires a learned categorical prior."
                )

            if not math.isclose(
                self.mutual_information_weight,
                0.5,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "This initialization requires mutual-information "
                    "weight 0.5."
                )

        if (
            self.wake_codebook_estimator == "analytic"
            and self.initialization != "stage2-checkpoint"
        ):
            raise ValueError(
                "The analytic estimator requires stage2-checkpoint "
                "initialization."
            )

    @property
    def learnable_prior(self) -> bool:
        return self.categorical_prior == "learned"
