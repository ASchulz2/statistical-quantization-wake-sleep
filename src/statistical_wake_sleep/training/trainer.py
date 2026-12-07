from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training.codebook_moments import (
    OnlineCodebookMomentUpdater,
)
from statistical_wake_sleep.training.metrics import (
    EpochMetricAccumulator,
    EpochMetrics,
    StepMetrics,
)
from statistical_wake_sleep.training.step_executor import TrainingStepExecutor


class WakeSleepTrainer:
    """Coordinate alternating Wake and Sleep optimization over epochs."""

    def __init__(
        self,
        model: WakeSleepModel,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()

        generative_weights = (
            self.config.objective_config.generative_regularizers
        )

        if (
            not self.model.generative.codebook.learnable_prior
            and generative_weights.categorical_prior_uniform_kl > 0.0
        ):
            raise ValueError(
                "categorical_prior_uniform_kl requires a learnable "
                "categorical prior."
            )

        if (
            self.config.codebook_update == "online-moments"
            and generative_weights.codebook_standard_normal_kl > 0.0
        ):
            raise ValueError(
                "codebook_standard_normal_kl requires "
                "codebook_update='gradient'."
            )

        self.device = self._resolve_device(self.config.device)
        self.model.to(self.device)

        # The executor owns all state needed to perform a training step.
        self.step_executor = TrainingStepExecutor(
            model=self.model,
            config=self.config,
            device=self.device,
        )

        self.history: list[EpochMetrics] = []

    @staticmethod
    def _resolve_device(device_spec: str) -> torch.device:
        if device_spec == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        try:
            device = torch.device(device_spec)
        except (RuntimeError, ValueError) as error:
            raise ValueError(
                f"Invalid device specification: {device_spec}"
            ) from error

        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA devices are currently supported.")

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        return device

    @property
    def generative_optimizer(self) -> torch.optim.Optimizer:
        """Expose the executor's optimizer for checkpoint compatibility."""
        return self.step_executor.generative_optimizer

    @property
    def recognition_optimizer(self) -> torch.optim.Optimizer:
        """Expose the executor's optimizer for checkpoint compatibility."""
        return self.step_executor.recognition_optimizer

    @property
    def codebook_moment_updater(self) -> OnlineCodebookMomentUpdater | None:
        """Expose online moment state for existing diagnostics and callers."""
        return self.step_executor.codebook_moment_updater

    @property
    def generator(self) -> torch.Generator:
        """Expose the executor's RNG for compatibility with existing callers."""
        return self.step_executor.generator

    def codebook_moment_updater_state_dict(self) -> dict | None:
        """Return online moment state for resumable checkpoints."""
        return self.step_executor.codebook_moment_updater_state_dict()

    def load_codebook_moment_updater_state(self, state: dict | None) -> None:
        """Restore online moment state from a resumable checkpoint."""
        self.step_executor.load_codebook_moment_updater_state(state)

    def sleep_moment_ema_state_dict(self) -> dict:
        """Return Sleep EMA diagnostics for resumable checkpoints."""
        return self.step_executor.sleep_moment_ema_state_dict()

    def load_sleep_moment_ema_state(self, state: dict | None) -> None:
        """Restore Sleep EMA diagnostics from a checkpoint."""
        self.step_executor.load_sleep_moment_ema_state(state)

    def train_step(self, batch: object) -> StepMetrics:
        """Execute one alternating Wake--Sleep optimization step."""
        return self.step_executor.train_step(batch)

    def fit(
        self,
        train_loader: Iterable[object],
        epochs: int | None = None,
    ) -> list[EpochMetrics]:
        """Train over multiple epochs and return sample-weighted metrics."""
        num_epochs = self.config.epochs if epochs is None else epochs

        if (
            isinstance(num_epochs, bool)
            or not isinstance(num_epochs, int)
            or num_epochs <= 0
        ):
            raise ValueError("epochs must be a positive integer.")

        if num_epochs > 1 and isinstance(train_loader, Iterator):
            raise TypeError(
                "train_loader must be re-iterable when training for "
                "more than one epoch."
            )

        epoch_results: list[EpochMetrics] = []

        for _epoch_offset in range(num_epochs):
            accumulator = EpochMetricAccumulator()

            for batch in train_loader:
                metrics = self.train_step(batch)
                accumulator.update(metrics)

            if accumulator.num_batches == 0:
                raise ValueError("train_loader produced no batches.")

            epoch_metrics = accumulator.finalize(
                epoch=len(self.history) + 1,
            )

            self.history.append(epoch_metrics)
            epoch_results.append(epoch_metrics)

        return epoch_results
