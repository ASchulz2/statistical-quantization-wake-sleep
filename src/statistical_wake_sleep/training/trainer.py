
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
    categorical_prior_uniform_kl,
    codebook_standard_normal_kl,
    conditional_codebook_kl,
    sleep_objective_terms,
    soft_commitment_mse,
    wake_objective_terms,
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
    recognition_conditional_codebook_kl: float = 0.0
    recognition_soft_commitment_mse_per_dimension: float = 0.0

    generative_categorical_prior_uniform_kl: float = 0.0
    generative_codebook_standard_normal_kl: float = 0.0

    wake_decoder_nll: float = 0.0
    wake_categorical_prior_nll: float = 0.0
    wake_codebook_nll: float = 0.0

    sleep_categorical_posterior_nll: float = 0.0
    sleep_conditional_gaussian_posterior_nll: float = 0.0




@dataclass(frozen=True)
class EpochMetrics:
    """Sample-weighted mean losses for one training epoch."""

    epoch: int
    wake_loss: float
    sleep_loss: float
    num_samples: int
    num_batches: int
    mutual_information: float = 0.0
    recognition_conditional_codebook_kl: float = 0.0
    recognition_soft_commitment_mse_per_dimension: float = 0.0

    generative_categorical_prior_uniform_kl: float = 0.0
    generative_codebook_standard_normal_kl: float = 0.0

    wake_decoder_nll: float = 0.0
    wake_categorical_prior_nll: float = 0.0
    wake_codebook_nll: float = 0.0

    sleep_categorical_posterior_nll: float = 0.0
    sleep_conditional_gaussian_posterior_nll: float = 0.0


class WakeSleepTrainer:
    """Coordinate alternating Wake and Sleep optimization."""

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

        # These recognition regularizers are configured but implemented
        # in a subsequent step. Reject nonzero weights rather than silently
        # ignoring them.
        recognition_weights = self.config.objective_config.recognition
        unsupported_weights = {
            name: getattr(recognition_weights, name)
            for name in (
                "categorical_prior_kl",
                "standard_normal_kl",
            )
            if getattr(recognition_weights, name) > 0.0
        }
        if unsupported_weights:
            names = ", ".join(unsupported_weights)
            raise NotImplementedError(
                "These recognition regularizers are not implemented yet: "
                f"{names}"
            )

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

    @staticmethod
    def _weighted_term(term: torch.Tensor, weight: float) -> torch.Tensor:
        if weight == 0.0:
            return term.new_zeros(())
        return weight * term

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

        objective_config = self.config.objective_config
        wake_weights = objective_config.wake
        sleep_weights = objective_config.sleep
        recognition_weights = objective_config.recognition

        # Recognition: estimate q_phi(k, z | x).
        # In online-moments mode, these statistics are reused by Wake.
        posterior_parameters = None

        if self.codebook_moment_updater is not None:
            with torch.no_grad():
                posterior_parameters = self.model.recognition(observations)

            self._update_codebook_from_posterior(posterior_parameters)

        # Wake: evaluate all three named generative terms using one
        # shared posterior sample.
        wake_terms = wake_objective_terms(
            self.model,
            observations,
            generator=self.generator,
            codebook_estimator=self.config.wake_codebook_estimator,
            posterior_parameters=posterior_parameters,
        )

        wake_loss = (
            self._weighted_term(
                wake_terms.decoder_nll,
                wake_weights.decoder_nll,
            )
            + self._weighted_term(
                wake_terms.categorical_prior_nll,
                wake_weights.categorical_prior_nll,
            )
            + self._weighted_term(
                wake_terms.codebook_nll,
                wake_weights.codebook_nll,
            )
        )

        generative_weights = (
            self.config.objective_config.generative_regularizers
        )

        # Categorical prior regularizer.
        prior_kl_weight = generative_weights.categorical_prior_uniform_kl

        if prior_kl_weight > 0.0:
            generative_categorical_prior_uniform_kl = (
                categorical_prior_uniform_kl(self.model)
            )
            prior_kl_contribution = self._weighted_term(
                generative_categorical_prior_uniform_kl,
                prior_kl_weight,
            )
        else:
            with torch.no_grad():
                generative_categorical_prior_uniform_kl = (
                    categorical_prior_uniform_kl(self.model)
                )

            prior_kl_contribution = wake_loss.new_zeros(())

        # Statistical codebook regularizer.
        codebook_kl_weight = generative_weights.codebook_standard_normal_kl

        if codebook_kl_weight > 0.0:
            generative_codebook_standard_normal_kl = (
                codebook_standard_normal_kl(self.model)
            )
            codebook_kl_contribution = self._weighted_term(
                generative_codebook_standard_normal_kl,
                codebook_kl_weight,
            )
        else:
            with torch.no_grad():
                generative_codebook_standard_normal_kl = (
                    codebook_standard_normal_kl(self.model)
                )

            codebook_kl_contribution = wake_loss.new_zeros(())

        generative_loss = (
            wake_loss
            + prior_kl_contribution
            + codebook_kl_contribution
        )

        if generative_loss.requires_grad:
            generative_loss.backward()
            self.generative_optimizer.step()

        self._zero_gradients()

        # Sleep: generate a fresh batch using the updated generative model.
        sleep_terms = sleep_objective_terms(
            self.model,
            batch_size=batch_size,
            generator=self.generator,
        )

        sleep_loss = (
            self._weighted_term(
                sleep_terms.categorical_posterior_nll,
                sleep_weights.categorical_posterior_nll,
            )
            + self._weighted_term(
                sleep_terms.conditional_gaussian_posterior_nll,
                sleep_weights.conditional_gaussian_posterior_nll,
            )
        )

        mutual_information_weight = (
            recognition_weights.mutual_information_reward
        )

        if mutual_information_weight > 0.0:
            mutual_information = categorical_mutual_information(
                self.model,
                observations,
            )
            mutual_information_contribution = (
                -mutual_information_weight * mutual_information
            )
        else:
            # Keep the diagnostic available without adding gradients.
            with torch.no_grad():
                mutual_information = categorical_mutual_information(
                    self.model,
                    observations,
                )

            mutual_information_contribution = sleep_loss.new_zeros(())

        conditional_codebook_kl_weight = (
            recognition_weights.conditional_codebook_kl
        )

        if conditional_codebook_kl_weight > 0.0:
            recognition_conditional_codebook_kl = (
                conditional_codebook_kl(
                    self.model,
                    observations,
                )
            )
            conditional_codebook_kl_contribution = self._weighted_term(
                recognition_conditional_codebook_kl,
                conditional_codebook_kl_weight,
            )
        else:
            # Preserve the diagnostic without introducing gradients.
            with torch.no_grad():
                recognition_conditional_codebook_kl = (
                    conditional_codebook_kl(
                        self.model,
                        observations,
                    )
                )

            conditional_codebook_kl_contribution = sleep_loss.new_zeros(())

        commitment_mse_weight = recognition_weights.commitment_mse

        if commitment_mse_weight > 0.0:
            recognition_soft_commitment_mse_per_dimension = (
                soft_commitment_mse(
                    self.model,
                    observations,
                )
            )
            commitment_mse_contribution = self._weighted_term(
                recognition_soft_commitment_mse_per_dimension,
                commitment_mse_weight,
            )
        else:
            # Preserve the diagnostic without introducing gradients.
            with torch.no_grad():
                recognition_soft_commitment_mse_per_dimension = (
                    soft_commitment_mse(
                        self.model,
                        observations,
                    )
                )

            commitment_mse_contribution = sleep_loss.new_zeros(())

        recognition_loss = (
            sleep_loss
            + mutual_information_contribution
            + conditional_codebook_kl_contribution
            + commitment_mse_contribution
        )

        if recognition_loss.requires_grad:
            recognition_loss.backward()
            self.recognition_optimizer.step()

        self._zero_gradients()

        return StepMetrics(
            wake_loss=float(wake_loss.detach().item()),
            sleep_loss=float(sleep_loss.detach().item()),
            mutual_information=float(mutual_information.detach().item()),
            batch_size=batch_size,
            wake_decoder_nll=float(wake_terms.decoder_nll.detach().item()),
            wake_categorical_prior_nll=float(
                wake_terms.categorical_prior_nll.detach().item()
            ),
            wake_codebook_nll=float(wake_terms.codebook_nll.detach().item()),
            sleep_categorical_posterior_nll=float(
                sleep_terms.categorical_posterior_nll.detach().item()
            ),
            sleep_conditional_gaussian_posterior_nll=float(
                sleep_terms.conditional_gaussian_posterior_nll.detach().item()
            ),
            recognition_conditional_codebook_kl=float(
                recognition_conditional_codebook_kl.detach().item()
            ),
            recognition_soft_commitment_mse_per_dimension=float(
                recognition_soft_commitment_mse_per_dimension.detach().item()
            ),
            generative_categorical_prior_uniform_kl=float(
                generative_categorical_prior_uniform_kl.detach().item()
            ),
            generative_codebook_standard_normal_kl=float(
                generative_codebook_standard_normal_kl.detach().item()
            ),
        )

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

        metric_names = (
            "wake_loss",
            "sleep_loss",
            "mutual_information",
            "wake_decoder_nll",
            "wake_categorical_prior_nll",
            "wake_codebook_nll",
            "sleep_categorical_posterior_nll",
            "sleep_conditional_gaussian_posterior_nll",
            "recognition_conditional_codebook_kl",
            "recognition_soft_commitment_mse_per_dimension",
            "generative_categorical_prior_uniform_kl",
            "generative_codebook_standard_normal_kl",
        )

        epoch_results: list[EpochMetrics] = []

        for _epoch_offset in range(num_epochs):
            totals = {name: 0.0 for name in metric_names}
            num_samples = 0
            num_batches = 0

            for batch in train_loader:
                metrics = self.train_step(batch)

                for name in metric_names:
                    totals[name] += (
                        getattr(metrics, name) * metrics.batch_size
                    )

                num_samples += metrics.batch_size
                num_batches += 1

            if num_batches == 0:
                raise ValueError("train_loader produced no batches.")

            means = {
                name: total / num_samples
                for name, total in totals.items()
            }

            epoch_metrics = EpochMetrics(
                epoch=len(self.history) + 1,
                num_samples=num_samples,
                num_batches=num_batches,
                **means,
            )

            self.history.append(epoch_metrics)
            epoch_results.append(epoch_metrics)

        return epoch_results
