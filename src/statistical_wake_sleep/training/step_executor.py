from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.optim import Adam

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    categorical_mutual_information,
    categorical_prior_kl,
    categorical_prior_uniform_kl,
    codebook_standard_normal_kl,
    conditional_codebook_kl,
    sleep_objective_terms,
    soft_commitment_mse,
    standard_normal_kl,
    shared_latent_kl,
    wake_objective_terms,
)
from statistical_wake_sleep.training.codebook_moments import (
    OnlineCodebookMomentUpdater,
)
from statistical_wake_sleep.training.metrics import StepMetrics
from statistical_wake_sleep.training.sleep_diagnostics import SleepMomentEMA


class TrainingStepExecutor:
    """Own the state and execution of one alternating Wake--Sleep step."""

    def __init__(
        self,
        model: WakeSleepModel,
        config: TrainingConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device

        if (
            config.objective_config.recognition.shared_latent_kl > 0.0
            and not model.shared_latent_enabled
        ):
            raise ValueError(
                "recognition.shared_latent_kl requires shared_latent=True."
            )

        if model.categorical_prior == "pixelcnn":
            if config.sleep_component_sampling != "standard":
                raise ValueError(
                    "The PixelCNN prior requires standard Sleep sampling."
                )
            if (
                config.objective_config.recognition.categorical_prior_kl
                != 0.0
            ):
                raise ValueError(
                    "The factorized categorical-prior KL is not supported "
                    "for the PixelCNN prior."
                )
            if (
                config.objective_config.generative_regularizers
                .categorical_prior_uniform_kl
                != 0.0
            ):
                raise ValueError(
                    "The factorized prior-uniform KL is not supported "
                    "for the PixelCNN prior."
                )

        codebook = self.model.generative.codebook
        self.codebook_moment_updater: OnlineCodebookMomentUpdater | None = None

        if self.config.codebook_update == "online-moments":
            codebook.means.requires_grad_(False)
            codebook.raw_variances.requires_grad_(False)
            self.codebook_moment_updater = OnlineCodebookMomentUpdater(
                decay=self.config.online_moments_decay,
                min_effective_mass=(
                    self.config.online_moments_min_effective_mass
                ),
                reference_batch_size=(
                    self.config.online_moments_reference_batch_size
                ),
                variance_epsilon=(
                    self.config.online_moments_variance_epsilon
                ),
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

        self.sleep_moment_ema = SleepMomentEMA(
            num_components=self.model.num_components,
            latent_dim=self.model.latent_dim,
            decay=self.config.sleep_diagnostics_decay,
            min_effective_mass=self.config.sleep_diagnostics_min_effective_mass,
            reference_batch_size=self.config.sleep_diagnostics_reference_batch_size,
        )

        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.config.seed)

    @staticmethod
    def _weighted_term(term: Tensor, weight: float) -> Tensor:
        if weight == 0.0:
            return term.new_zeros(())
        return weight * term

    def _evaluate_weighted_term(
        self,
        objective: Callable[[], Tensor],
        weight: float,
        *,
        sign: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate a diagnostic and return its weighted objective contribution."""
        if weight > 0.0:
            term = objective()
            contribution = sign * self._weighted_term(term, weight)
        else:
            with torch.no_grad():
                term = objective()
            contribution = term.new_zeros(())

        return term, contribution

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

    def sleep_moment_ema_state_dict(self) -> dict:
        return self.sleep_moment_ema.state_dict()

    def load_sleep_moment_ema_state(self, state: dict | None) -> None:
        self.sleep_moment_ema.load_state_dict(state)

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

        # Compute q_phi(k, z | x) once and share it across Wake,
        # online codebook updates, and every recognition regularizer.
        # A graph is required only when at least one recognition regularizer
        # contributes to the objective; otherwise this is diagnostic-only.
        recognition_regularizer_weights = (
            recognition_weights.mutual_information_reward,
            recognition_weights.categorical_prior_kl,
            recognition_weights.conditional_codebook_kl,
            recognition_weights.commitment_mse,
            recognition_weights.standard_normal_kl,
            recognition_weights.shared_latent_kl,
        )
        recognition_regularizers_require_grad = any(
            weight > 0.0 for weight in recognition_regularizer_weights
        )
        shared_latents = None
        recognition_context = None
        with torch.set_grad_enabled(recognition_regularizers_require_grad):
            if self.model.shared_latent_enabled:
                recognition_context = (
                    self.model.recognition.encode_shared_context(observations)
                )
                shared_latents = (
                    self.model.recognition.sample_shared_from_context(
                        recognition_context,
                        generator=self.generator,
                    )
                )
                posterior_parameters = (
                    self.model.recognition.conditional_parameters_from_context(
                        recognition_context,
                        shared_latents,
                    )
                )
            else:
                posterior_parameters = self.model.recognition(observations)

        if self.codebook_moment_updater is not None:
            self._update_codebook_from_posterior(posterior_parameters)

        # Wake: evaluate all three named generative terms using one
        # shared posterior sample.
        wake_terms = wake_objective_terms(
            self.model,
            observations,
            generator=self.generator,
            codebook_estimator=self.config.wake_codebook_estimator,
            posterior_parameters=posterior_parameters,
            shared_latents=shared_latents,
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
            + self._weighted_term(
                wake_terms.shared_latent_prior_nll
                if wake_terms.shared_latent_prior_nll is not None
                else observations.new_zeros(()),
                wake_weights.shared_latent_prior_nll,
            )
        )

        generative_weights = objective_config.generative_regularizers

        # Generative regularizers remain diagnostic-only when their weights
        # are zero, so they do not create gradients for disabled terms.
        generative_categorical_prior_uniform_kl, prior_kl_contribution = (
            self._evaluate_weighted_term(
                lambda: categorical_prior_uniform_kl(self.model),
                generative_weights.categorical_prior_uniform_kl,
            )
        )
        generative_codebook_standard_normal_kl, codebook_kl_contribution = (
            self._evaluate_weighted_term(
                lambda: codebook_standard_normal_kl(self.model),
                generative_weights.codebook_standard_normal_kl,
            )
        )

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
            component_sampling=self.config.sleep_component_sampling,
        )
        sleep_ema_metrics = self.sleep_moment_ema.update(
            component_indices=sleep_terms.diagnostics.component_indices,
            posterior_means=sleep_terms.diagnostics.posterior_means,
            posterior_variances=sleep_terms.diagnostics.posterior_variances,
            codebook_means=sleep_terms.diagnostics.codebook_means,
            codebook_variances=sleep_terms.diagnostics.codebook_variances,
        )

        sleep_moment_matching_loss = (
            sleep_terms.moment_matching_mean_mse
            + sleep_weights.moment_matching_variance_weight
            * sleep_terms.moment_matching_variance_mse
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
            + self._weighted_term(
                sleep_terms.shared_gaussian_posterior_nll
                if sleep_terms.shared_gaussian_posterior_nll is not None
                else observations.new_zeros(()),
                sleep_weights.shared_gaussian_posterior_nll,
            )
            + self._weighted_term(
                sleep_moment_matching_loss,
                sleep_weights.moment_matching,
            )
        )

        # Recognition regularizers reuse the precomputed posterior. The
        # weighted-term helper suppresses autograd for each zero-weight term.
        mutual_information, mutual_information_contribution = (
            self._evaluate_weighted_term(
                lambda: categorical_mutual_information(
                    self.model,
                    observations,
                    posterior_parameters=posterior_parameters,
                ),
                recognition_weights.mutual_information_reward,
                sign=-1.0,
            )
        )
        (
            recognition_categorical_prior_kl,
            categorical_prior_kl_contribution,
        ) = self._evaluate_weighted_term(
            lambda: categorical_prior_kl(
                self.model,
                observations,
                posterior_parameters=posterior_parameters,
            ),
            recognition_weights.categorical_prior_kl,
        )
        (
            recognition_conditional_codebook_kl,
            conditional_codebook_kl_contribution,
        ) = self._evaluate_weighted_term(
            lambda: conditional_codebook_kl(
                self.model,
                observations,
                posterior_parameters=posterior_parameters,
            ),
            recognition_weights.conditional_codebook_kl,
        )
        (
            recognition_soft_commitment_mse_per_dimension,
            commitment_mse_contribution,
        ) = self._evaluate_weighted_term(
            lambda: soft_commitment_mse(
                self.model,
                observations,
                posterior_parameters=posterior_parameters,
            ),
            recognition_weights.commitment_mse,
        )
        (
            recognition_standard_normal_kl,
            standard_normal_kl_contribution,
        ) = self._evaluate_weighted_term(
            lambda: standard_normal_kl(
                self.model,
                observations,
                posterior_parameters=posterior_parameters,
            ),
            recognition_weights.standard_normal_kl,
        )
        if self.model.shared_latent_enabled:
            (
                recognition_shared_latent_kl,
                shared_latent_kl_contribution,
            ) = self._evaluate_weighted_term(
                lambda: shared_latent_kl(
                    self.model,
                    observations,
                    shared_context=recognition_context,
                ),
                recognition_weights.shared_latent_kl,
            )
        else:
            recognition_shared_latent_kl = observations.new_zeros(())
            shared_latent_kl_contribution = observations.new_zeros(())

        recognition_loss = (
            sleep_loss
            + mutual_information_contribution
            + categorical_prior_kl_contribution
            + conditional_codebook_kl_contribution
            + commitment_mse_contribution
            + standard_normal_kl_contribution
            + shared_latent_kl_contribution
        )

        if recognition_loss.requires_grad:
            recognition_loss.backward()
            self.recognition_optimizer.step()

        self._zero_gradients()

        return StepMetrics(
            wake_loss=float(wake_loss.detach().item()),
            sleep_loss=float(sleep_loss.detach().item()),
            generative_objective=float(generative_loss.detach().item()),
            recognition_objective=float(recognition_loss.detach().item()),
            sleep_moment_matching_loss=float(
                sleep_moment_matching_loss.detach().item()
            ),
            sleep_moment_matching_mean_mse=float(
                sleep_terms.moment_matching_mean_mse.detach().item()
            ),
            sleep_moment_matching_variance_mse=float(
                sleep_terms.moment_matching_variance_mse.detach().item()
            ),
            mutual_information=float(mutual_information.detach().item()),
            batch_size=batch_size,
            wake_decoder_nll=float(wake_terms.decoder_nll.detach().item()),
            wake_categorical_prior_nll=float(
                wake_terms.categorical_prior_nll.detach().item()
            ),
            wake_codebook_nll=float(wake_terms.codebook_nll.detach().item()),
            wake_shared_latent_prior_nll=float(
                (
                    wake_terms.shared_latent_prior_nll
                    if wake_terms.shared_latent_prior_nll is not None
                    else observations.new_zeros(())
                ).detach().item()
            ),
            sleep_categorical_posterior_nll=float(
                sleep_terms.categorical_posterior_nll.detach().item()
            ),
            sleep_conditional_gaussian_posterior_nll=float(
                sleep_terms.conditional_gaussian_posterior_nll.detach().item()
            ),
            sleep_shared_gaussian_posterior_nll=float(
                (
                    sleep_terms.shared_gaussian_posterior_nll
                    if sleep_terms.shared_gaussian_posterior_nll is not None
                    else observations.new_zeros(())
                ).detach().item()
            ),
            recognition_conditional_codebook_kl=float(
                recognition_conditional_codebook_kl.detach().item()
            ),
            recognition_soft_commitment_mse_per_dimension=float(
                recognition_soft_commitment_mse_per_dimension.detach().item()
            ),
            recognition_categorical_prior_kl=float(
                recognition_categorical_prior_kl.detach().item()
            ),
            recognition_standard_normal_kl=float(
                recognition_standard_normal_kl.detach().item()
            ),
            recognition_shared_latent_kl=float(
                recognition_shared_latent_kl.detach().item()
            ),
            generative_categorical_prior_uniform_kl=float(
                generative_categorical_prior_uniform_kl.detach().item()
            ),
            generative_codebook_standard_normal_kl=float(
                generative_codebook_standard_normal_kl.detach().item()
            ),
            sleep_batch_component_coverage=(
                sleep_terms.diagnostics.component_coverage
            ),
            sleep_importance_weight_ess_fraction=(
                sleep_terms.diagnostics.importance_weight_ess_fraction
            ),
            sleep_ema_mean_rmse=sleep_ema_metrics.mean_rmse,
            sleep_ema_log_variance_rmse=sleep_ema_metrics.log_variance_rmse,
            sleep_ema_component_coverage=sleep_ema_metrics.component_coverage,
            sleep_ema_recovered_within_variance=(
                sleep_ema_metrics.recovered_within_variance
            ),
            sleep_ema_recovered_between_variance=(
                sleep_ema_metrics.recovered_between_variance
            ),
        )
