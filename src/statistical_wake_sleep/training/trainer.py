from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.optim import Adam

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    categorical_mutual_information,
    rao_blackwellized_wake_objective,
    sleep_objective,
    wake_objective,
    wake_objective_without_codebook,
)
from statistical_wake_sleep.training.codebook_moments import (
    OnlineCodebookMomentUpdater,
)


@dataclass(frozen=True)
class StepMetrics:
    """Metrics returned by one Wake-Sleep training step."""

    wake_loss: float
    sleep_loss: float
    batch_size: int
    mutual_information: float = 0.0


@dataclass(frozen=True)
class EpochMetrics:
    """Sample-weighted mean losses for one training epoch."""

    epoch: int
    wake_loss: float
    sleep_loss: float
    num_samples: int
    num_batches: int
    mutual_information: float = 0.0


class WakeSleepTrainer:
    """Coordinate alternating Wake and Sleep optimization."""

    def __init__(
        self,
        model: WakeSleepModel,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()

        self.device = self._resolve_device(self.config.device)
        self.model.to(self.device)

        codebook = self.model.generative.codebook
        self.codebook_moment_updater: OnlineCodebookMomentUpdater | None = None

        if self.config.codebook_update == "online-moments":
            codebook.means.requires_grad_(False)
            codebook.raw_variances.requires_grad_(False)
            self.codebook_moment_updater = OnlineCodebookMomentUpdater(
                decay=self.config.online_moments_decay,
                min_effective_mass=self.config.online_moments_min_effective_mass,
                reference_batch_size=(
                    self.config.online_moments_reference_batch_size
                ),
                variance_epsilon=self.config.online_moments_variance_epsilon,
            )
        else:
            codebook.means.requires_grad_(True)
            codebook.raw_variances.requires_grad_(True)

        self.generative_optimizer = Adam(
            (
                parameter
                for parameter in self.model.generative_parameters()
                if parameter.requires_grad
            ),
            lr=self.config.learning_rate,
        )
        self.recognition_optimizer = Adam(
            self.model.recognition_parameters(),
            lr=self.config.learning_rate,
        )

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.config.seed)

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
            raise ValueError(f"Invalid device specification: {device_spec}") from error

        if device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA devices are currently supported.")

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        return device

    def _prepare_observations(self, batch: object) -> Tensor:
        """Extract, flatten, and transfer observations from a data-loader batch."""
        if isinstance(batch, Tensor):
            observations = batch
        elif (
            isinstance(batch, (tuple, list))
            and len(batch) > 0
            and isinstance(batch[0], Tensor)
        ):
            # Supports common batches such as (images, labels).
            observations = batch[0]
        else:
            raise TypeError(
                "A batch must be a tensor or a tuple/list whose first "
                "element is an observation tensor."
            )

        if observations.ndim < 2:
            raise ValueError("Observations must include a batch dimension.")

        if observations.shape[0] == 0:
            raise ValueError("Observation batches must not be empty.")

        observations = observations.to(
            device=self.device,
            dtype=torch.float32,
        )

        # The current models expect flattened observation vectors.
        observations = observations.flatten(start_dim=1)

        expected_dim = self.model.generative.observation_dim
        if observations.shape[1] != expected_dim:
            raise ValueError(
                f"Expected observation dimension {expected_dim}, "
                f"received {observations.shape[1]}."
            )

        return observations

    def _zero_gradients(self) -> None:
        self.generative_optimizer.zero_grad(set_to_none=True)
        self.recognition_optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def _update_codebook_from_posterior(
        self,
        posterior_parameters: tuple[Tensor, Tensor, Tensor],
    ) -> None:
        """Update the codebook from previously computed recognition statistics."""
        if self.codebook_moment_updater is None:
            return

        logits, posterior_means, posterior_variances = posterior_parameters
        responsibilities = torch.softmax(logits, dim=-1)

        self.codebook_moment_updater.update(
            self.model.generative.codebook,
            responsibilities,
            posterior_means,
            posterior_variances,
        )

    def codebook_moment_updater_state_dict(self) -> dict | None:
        """Return online moment state for resumable checkpoints."""
        if self.codebook_moment_updater is None:
            return None
        return self.codebook_moment_updater.state_dict()

    def load_codebook_moment_updater_state(self, state: dict | None) -> None:
        """Restore online moment state from a resumable checkpoint."""
        if self.codebook_moment_updater is None:
            if state is not None:
                raise ValueError(
                    "Checkpoint contains online moment state, but the "
                    "trainer uses gradient codebook updates."
                )
            return

        if state is None:
            raise ValueError(
                "Checkpoint does not contain the online codebook moment state."
            )

        self.codebook_moment_updater.load_state_dict(
            state,
            self.model.generative.codebook,
        )

    def train_step(self, batch: object) -> StepMetrics:
        """Perform recognition, codebook, Wake, and Sleep updates."""
        observations = self._prepare_observations(batch)
        batch_size = observations.shape[0]

        self.model.train()
        self._zero_gradients()

        # Recognition: estimate q_phi(k, z | x).
        # In online-moments mode, these statistics are reused by Wake.
        posterior_parameters = None

        if self.codebook_moment_updater is not None:
            with torch.no_grad():
                posterior_parameters = self.model.recognition(observations)

            # Statistical codebook update: q_phi -> p_eta.
            self._update_codebook_from_posterior(posterior_parameters)

        # Wake: update the remaining generative parameters.
        if self.config.wake_codebook_estimator == "analytic":
            wake_loss = rao_blackwellized_wake_objective(
                self.model,
                observations,
                generator=self.generator,
                posterior_parameters=posterior_parameters,
            )
        elif self.config.wake_codebook_estimator == "sampled":
            wake_loss = wake_objective(
                self.model,
                observations,
                generator=self.generator,
                posterior_parameters=posterior_parameters,
            )
        else:
            wake_loss = wake_objective_without_codebook(
                self.model,
                observations,
                generator=self.generator,
                posterior_parameters=posterior_parameters,
            )

        wake_loss.backward()
        self.generative_optimizer.step()

        # Clear gradients before the independent Sleep phase.
        self._zero_gradients()

        # Sleep: generate a fresh batch using the updated generative model.
        sleep_loss = sleep_objective(
            self.model,
            batch_size=batch_size,
            generator=self.generator,
        )

        if self.config.mutual_information_weight > 0.0:
            mutual_information = categorical_mutual_information(
                self.model,
                observations,
            )
        else:
            mutual_information = sleep_loss.new_zeros(())

        recognition_loss = (
            sleep_loss
            - self.config.mutual_information_weight * mutual_information
        )

        recognition_loss.backward()
        self.recognition_optimizer.step()

        # Leave no stale gradients between training steps.
        self._zero_gradients()

        return StepMetrics(
            wake_loss=float(wake_loss.detach().item()),
            sleep_loss=float(sleep_loss.detach().item()),
            mutual_information=float(mutual_information.detach().item()),
            batch_size=batch_size,
        )

    def fit(
        self,
        train_loader: Iterable[object],
        epochs: int | None = None,
    ) -> list[EpochMetrics]:
        """Train over multiple epochs and return metrics from this fit call."""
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
            total_wake_loss = 0.0
            total_sleep_loss = 0.0
            total_mutual_information = 0.0
            num_samples = 0
            num_batches = 0

            for batch in train_loader:
                metrics = self.train_step(batch)

                # Weight batch means by their number of observations.
                total_wake_loss += metrics.wake_loss * metrics.batch_size
                total_sleep_loss += metrics.sleep_loss * metrics.batch_size
                total_mutual_information += (
                    metrics.mutual_information * metrics.batch_size
                )

                num_samples += metrics.batch_size
                num_batches += 1

            if num_batches == 0:
                raise ValueError("train_loader produced no batches.")

            epoch_metrics = EpochMetrics(
                epoch=len(self.history) + 1,
                wake_loss=total_wake_loss / num_samples,
                sleep_loss=total_sleep_loss / num_samples,
                mutual_information=total_mutual_information / num_samples,
                num_samples=num_samples,
                num_batches=num_batches,
            )

            self.history.append(epoch_metrics)
            epoch_results.append(epoch_metrics)

        return epoch_results
