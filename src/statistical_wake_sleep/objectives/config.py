from __future__ import annotations

import math
from dataclasses import dataclass, fields


def _validate_nonnegative_weights(config: object) -> None:
    """Validate all scalar weights in a frozen objective configuration."""
    for definition in fields(config):
        value = getattr(config, definition.name)

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0.0
        ):
            raise ValueError(
                f"{definition.name} must be a nonnegative finite number."
            )


@dataclass(frozen=True, slots=True)
class WakeLossWeights:
    """Weights of the individual generative Wake objective terms."""

    decoder_nll: float = 1.0
    categorical_prior_nll: float = 1.0
    codebook_nll: float = 1.0
    shared_latent_prior_nll: float = 1.0

    def __post_init__(self) -> None:
        _validate_nonnegative_weights(self)


@dataclass(frozen=True, slots=True)
class SleepLossWeights:
    """Weights of the individual recognition Sleep objective terms."""

    categorical_posterior_nll: float = 1.0
    conditional_gaussian_posterior_nll: float = 1.0
    shared_gaussian_posterior_nll: float = 1.0
    moment_matching: float = 0.0
    moment_matching_variance_weight: float = 1.0

    def __post_init__(self) -> None:
        _validate_nonnegative_weights(self)


@dataclass(frozen=True, slots=True)
class GenerativeRegularizerWeights:
    """Weights of regularizers acting on the generative model."""

    categorical_prior_uniform_kl: float = 0.0
    codebook_standard_normal_kl: float = 0.0

    def __post_init__(self) -> None:
        _validate_nonnegative_weights(self)


@dataclass(frozen=True, slots=True)
class RecognitionObjectiveWeights:
    """Weights of additional recognition objectives and regularizers.

    The mutual-information coefficient is nonnegative. Its contribution
    is subtracted from the recognition loss because it is a reward.
    """

    mutual_information_reward: float = 0.0
    categorical_prior_kl: float = 0.0
    conditional_codebook_kl: float = 0.0
    commitment_mse: float = 0.0
    standard_normal_kl: float = 0.0
    shared_latent_kl: float = 0.0

    def __post_init__(self) -> None:
        _validate_nonnegative_weights(self)


@dataclass(frozen=True, slots=True)
class ObjectiveConfig:
    """Complete configuration of independently weighted objective terms."""

    wake: WakeLossWeights = WakeLossWeights()
    sleep: SleepLossWeights = SleepLossWeights()
    recognition: RecognitionObjectiveWeights = RecognitionObjectiveWeights()
    generative_regularizers: GenerativeRegularizerWeights = (
        GenerativeRegularizerWeights()
    )

    def __post_init__(self) -> None:
        if not isinstance(self.wake, WakeLossWeights):
            raise TypeError("wake must be a WakeLossWeights instance.")

        if not isinstance(self.sleep, SleepLossWeights):
            raise TypeError("sleep must be a SleepLossWeights instance.")

        if not isinstance(self.recognition, RecognitionObjectiveWeights):
            raise TypeError(
                "recognition must be a RecognitionObjectiveWeights instance."
            )
        if not isinstance(
            self.generative_regularizers,
            GenerativeRegularizerWeights,
        ):
            raise TypeError(
                "generative_regularizers must be a "
                "GenerativeRegularizerWeights instance."
            )