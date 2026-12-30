
from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class StepMetrics:
    """Metrics returned by one Wake-Sleep training step."""

    wake_loss: float
    sleep_loss: float
    batch_size: int

    mutual_information: float = 0.0

    recognition_conditional_codebook_kl: float = 0.0
    recognition_soft_commitment_mse_per_dimension: float = 0.0
    recognition_categorical_prior_kl: float = 0.0
    recognition_standard_normal_kl: float = 0.0
    recognition_shared_latent_kl: float = 0.0

    generative_categorical_prior_uniform_kl: float = 0.0
    generative_codebook_standard_normal_kl: float = 0.0

    wake_decoder_nll: float = 0.0
    wake_categorical_prior_nll: float = 0.0
    wake_codebook_nll: float = 0.0
    wake_shared_latent_prior_nll: float = 0.0

    sleep_categorical_posterior_nll: float = 0.0
    sleep_conditional_gaussian_posterior_nll: float = 0.0
    sleep_shared_gaussian_posterior_nll: float = 0.0
    sleep_moment_matching_loss: float = 0.0
    sleep_moment_matching_mean_mse: float = 0.0
    sleep_moment_matching_variance_mse: float = 0.0
    generative_objective: float = 0.0
    recognition_objective: float = 0.0
    sleep_batch_component_coverage: float = 0.0
    sleep_importance_weight_ess_fraction: float = 1.0
    sleep_ema_mean_rmse: float = 0.0
    sleep_ema_log_variance_rmse: float = 0.0
    sleep_ema_component_coverage: float = 0.0
    sleep_ema_recovered_within_variance: float = 0.0
    sleep_ema_recovered_between_variance: float = 0.0


@dataclass(frozen=True)
class EpochMetrics:
    """Sample-weighted mean metrics for one training epoch."""

    epoch: int
    wake_loss: float
    sleep_loss: float
    num_samples: int
    num_batches: int

    mutual_information: float = 0.0

    recognition_conditional_codebook_kl: float = 0.0
    recognition_soft_commitment_mse_per_dimension: float = 0.0
    recognition_categorical_prior_kl: float = 0.0
    recognition_standard_normal_kl: float = 0.0
    recognition_shared_latent_kl: float = 0.0

    generative_categorical_prior_uniform_kl: float = 0.0
    generative_codebook_standard_normal_kl: float = 0.0

    wake_decoder_nll: float = 0.0
    wake_categorical_prior_nll: float = 0.0
    wake_codebook_nll: float = 0.0
    wake_shared_latent_prior_nll: float = 0.0

    sleep_categorical_posterior_nll: float = 0.0
    sleep_conditional_gaussian_posterior_nll: float = 0.0
    sleep_shared_gaussian_posterior_nll: float = 0.0
    sleep_moment_matching_loss: float = 0.0
    sleep_moment_matching_mean_mse: float = 0.0
    sleep_moment_matching_variance_mse: float = 0.0
    generative_objective: float = 0.0
    recognition_objective: float = 0.0
    sleep_batch_component_coverage: float = 0.0
    sleep_importance_weight_ess_fraction: float = 1.0
    sleep_ema_mean_rmse: float = 0.0
    sleep_ema_log_variance_rmse: float = 0.0
    sleep_ema_component_coverage: float = 0.0
    sleep_ema_recovered_within_variance: float = 0.0
    sleep_ema_recovered_between_variance: float = 0.0


STEP_METRIC_NAMES = tuple(
    definition.name
    for definition in fields(StepMetrics)
    if definition.name != "batch_size"
)


class EpochMetricAccumulator:
    """Accumulate batch metrics using the number of observations as weight."""

    def __init__(self) -> None:
        self._totals = {name: 0.0 for name in STEP_METRIC_NAMES}
        self.num_samples = 0
        self.num_batches = 0

    def update(self, metrics: StepMetrics) -> None:
        if not isinstance(metrics, StepMetrics):
            raise TypeError("metrics must be a StepMetrics instance.")

        if metrics.batch_size <= 0:
            raise ValueError("metrics.batch_size must be positive.")

        for name in STEP_METRIC_NAMES:
            self._totals[name] += (
                getattr(metrics, name) * metrics.batch_size
            )

        self.num_samples += metrics.batch_size
        self.num_batches += 1

    def finalize(self, epoch: int) -> EpochMetrics:
        if self.num_batches == 0:
            raise ValueError("Cannot finalize an empty epoch.")

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
            raise ValueError("epoch must be a positive integer.")

        means = {
            name: total / self.num_samples
            for name, total in self._totals.items()
        }

        return EpochMetrics(
            epoch=epoch,
            num_samples=self.num_samples,
            num_batches=self.num_batches,
            **means,
        )
