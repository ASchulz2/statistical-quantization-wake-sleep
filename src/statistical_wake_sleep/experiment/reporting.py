
"""Reporting helpers for experiment execution."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from statistical_wake_sleep.evaluation import (
    ComponentDigitAssociations,
    ValidationMetrics,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training import EpochMetrics, WakeSleepTrainer


def _format_runtime(seconds: float) -> str:
    """Format elapsed wall-clock seconds as HH:MM:SS.ss."""
    total_centiseconds = int(round(seconds * 100.0))
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{whole_seconds:02d}."
        f"{centiseconds:02d}"
    )


def _normalize_epoch_runtime_seconds(
    values: list[float | None] | tuple[float | None, ...] | None,
    expected_length: int,
) -> list[float | None]:
    """Validate runtime values and preserve alignment with epoch records."""
    if values is None:
        return [None] * expected_length

    if not isinstance(values, (list, tuple)) or len(values) != expected_length:
        raise ValueError(
            "Epoch runtime and training histories must have the same length."
        )

    normalized: list[float | None] = []
    for epoch, seconds in enumerate(values, start=1):
        if seconds is None:
            normalized.append(None)
            continue
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds < 0.0
        ):
            raise ValueError(
                f"Runtime for epoch {epoch} must be finite and nonnegative."
            )
        normalized.append(float(seconds))

    return normalized


def print_runtime_summary(
    epoch_runtime_seconds: list[float | None],
) -> None:
    """Print cumulative and mean training-plus-validation runtime."""
    measured = [
        seconds
        for seconds in epoch_runtime_seconds
        if seconds is not None
    ]

    print("\nRuntime (training + validation)")
    if not measured:
        print("  Timing data:                unavailable")
        return

    total_seconds = sum(measured)
    mean_seconds = total_seconds / len(measured)
    print(f"  Total measured time:        {_format_runtime(total_seconds)}")
    print(f"  Mean epoch time:            {_format_runtime(mean_seconds)}")
    print(
        "  Timed epochs:               "
        f"{len(measured)}/{len(epoch_runtime_seconds)}"
    )
    if len(measured) != len(epoch_runtime_seconds):
        print(
            "  Older epochs without timing:"
            f" {len(epoch_runtime_seconds) - len(measured)}"
        )


def check_finite_values(
    model: WakeSleepModel,
    training_metrics: EpochMetrics,
    validation_metrics: ValidationMetrics,
) -> None:
    """Check training metrics and model parameters for numerical stability."""
    validation_soft_commitment = (
        validation_metrics.recognition_soft_commitment_mse_per_dimension
    )
    if validation_soft_commitment is None:
        raise FloatingPointError(
            "Validation soft commitment MSE per dimension is unavailable."
        )

    metrics = {
        "Training Wake loss": training_metrics.wake_loss,
        "Training Sleep loss": training_metrics.sleep_loss,
        "Validation Wake loss": validation_metrics.validation_wake_loss,
        "Validation reconstruction NLL": validation_metrics.reconstruction_nll,
        "Validation soft commitment MSE per dimension": (
            validation_soft_commitment
        ),
        "Categorical prior NLL": validation_metrics.categorical_prior_nll,
        "Training mutual information": training_metrics.mutual_information,
        "Training conditional codebook KL": (
            training_metrics.recognition_conditional_codebook_kl
        ),
        "Training soft commitment MSE per dimension": (
            training_metrics.recognition_soft_commitment_mse_per_dimension
        ),
        "Training categorical prior KL to uniform": (
            training_metrics.generative_categorical_prior_uniform_kl
        ),
        "Training codebook KL to standard normal": (
            training_metrics.generative_codebook_standard_normal_kl
        ),
    }

    for name, value in metrics.items():
        if not math.isfinite(value):
            raise FloatingPointError(f"{name} is not finite: {value}")

    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise FloatingPointError(
                f"Model parameter '{name}' contains non-finite values."
            )


def print_epoch_metrics(
    training_metrics: EpochMetrics,
    validation_metrics: ValidationMetrics,
    *,
    categorical_prior: str = "learned",
    codebook_structure: str = "global",
    epoch_runtime_seconds: float | None = None,
    num_pixels: int = 784,
) -> None:
    """Print training and validation metrics for one epoch."""
    print(f"\n{'=' * 65}")
    print(f"Epoch {training_metrics.epoch}")
    if (
        isinstance(num_pixels, bool)
        or not isinstance(num_pixels, int)
        or num_pixels <= 0
    ):
        raise ValueError("num_pixels must be a positive integer.")
    if epoch_runtime_seconds is not None:
        if (
            isinstance(epoch_runtime_seconds, bool)
            or not isinstance(epoch_runtime_seconds, (int, float))
            or not math.isfinite(epoch_runtime_seconds)
            or epoch_runtime_seconds < 0.0
        ):
            raise ValueError(
                "epoch_runtime_seconds must be finite and nonnegative."
            )
        print(
            "  Runtime (training + validation): "
            f"{_format_runtime(epoch_runtime_seconds)}"
        )

    print("\nTraining")
    print(f"  Wake loss:                 {training_metrics.wake_loss:.6f}")
    print(f"  Sleep loss:                {training_metrics.sleep_loss:.6f}")
    information_label = (
        "Sum position-wise MI:      "
        if codebook_structure == "spatial"
        else "Mutual information:       "
    )
    print(
        f"  {information_label}"
        f"{training_metrics.mutual_information:.4f} nats"
    )
    print(f"  Samples:                   {training_metrics.num_samples}")
    print(f"  Batches:                   {training_metrics.num_batches}")

    print("\nValidation")
    print(
        "  Wake loss:                 "
        f"{validation_metrics.validation_wake_loss:.6f}"
    )
    print(
        "  Reconstruction NLL:       "
        f"{validation_metrics.reconstruction_nll:.6f}"
    )
    print(
        "  Reconstruction NLL/pixel: "
        f"{validation_metrics.reconstruction_nll / num_pixels:.6f}"
    )
    validation_soft_commitment = (
        validation_metrics.recognition_soft_commitment_mse_per_dimension
    )
    if validation_soft_commitment is not None:
        soft_commitment_label = (
            "  Sum position-wise soft commitment MSE/dim:"
            if codebook_structure == "spatial"
            else "  Soft commitment MSE/dim:"
        )
        print(f"{soft_commitment_label} {validation_soft_commitment:.6f}")

    print("\nCategorical posterior")
    print(
        "  Mean entropy:              "
        f"{validation_metrics.mean_posterior_entropy_nats:.4f} nats"
    )
    print(
        "  Aggregate entropy:         "
        f"{validation_metrics.aggregate_posterior_entropy_nats:.4f} nats"
    )
    print(
        "  Aggregate perplexity:      "
        f"{validation_metrics.aggregate_posterior_perplexity:.2f}"
    )
    print(
        "  Hard component utilization:"
        f" {validation_metrics.hard_components_used}/"
        f"{len(validation_metrics.hard_component_counts)}"
    )

    print("\nCategorical prior")
    prior_entropy_label = (
        "Mean prior marginal entropy:"
        if categorical_prior == "pixelcnn"
        else "Prior entropy:             "
    )
    prior_perplexity_label = (
        "Geometric mean site perplexity:"
        if categorical_prior == "pixelcnn"
        else "Prior perplexity:          "
    )
    print(
        f"  {prior_entropy_label} "
        f"{validation_metrics.prior_entropy_nats:.4f} nats"
    )
    print(
        f"  {prior_perplexity_label} "
        f"{validation_metrics.prior_perplexity:.2f}"
    )
    print(
        "  Joint prior NLL:           "
        f"{validation_metrics.categorical_prior_nll:.6f} nats/map"
    )
    if validation_metrics.prior_marginal_estimation_samples:
        print(
            "  Prior marginal estimate:   "
            f"{validation_metrics.prior_marginal_estimation_samples} sampled maps"
        )
        print("  Prior-uniform KL:          not applicable (autoregressive prior)")
    else:
        print(
            "  KL(p_pi || Uniform):      "
            f"{training_metrics.generative_categorical_prior_uniform_kl:.6f} nats"
        )

    print("\nStatistical codebook")
    print(
        "  Variance min/mean/max:      "
        f"{validation_metrics.codebook_variance_min:.4f} / "
        f"{validation_metrics.codebook_variance_mean:.4f} / "
        f"{validation_metrics.codebook_variance_max:.4f}"
    )
    print(
        "  KL(p_eta || N(0,I)):      "
        f"{training_metrics.generative_codebook_standard_normal_kl:.6f} nats"
    )

    validation_information_label = (
        "  Sum position-wise MI:      "
        if codebook_structure == "spatial"
        else "  Mutual information I_q(X;K): "
    )
    print(
        validation_information_label
        + f"{validation_metrics.mutual_information_x_k_nats:.4f} nats"
    )
    print(
        "  Training conditional codebook KL: "
        f"{training_metrics.recognition_conditional_codebook_kl:.6f} nats"
    )
    print(
        "  Training soft commitment MSE/dim: "
        f"{training_metrics.recognition_soft_commitment_mse_per_dimension:.6f}"
    )
    divergence_label = (
        "  Sum position-wise KL:      "
        if codebook_structure == "spatial"
        else "  Aggregate posterior-prior KL:"
    )
    print(
        divergence_label
        + f" {validation_metrics.aggregate_posterior_prior_kl_nats:.4f} nats"
    )
    if validation_metrics.recognition_posterior_mean_rms is not None:
        print("\nRecognition posterior variance")
        print(
            "  Posterior mean RMS:        "
            f"{validation_metrics.recognition_posterior_mean_rms:.4f}"
        )
        print(
            "  Within-component variance:"
            f" {validation_metrics.recognition_within_component_variance_mean:.4f}"
        )
        print(
            "  Between-observation variance:"
            f" {validation_metrics.recognition_between_observation_variance_mean:.4f}"
        )
        print(
            "  Total posterior variance:"
            f" {validation_metrics.recognition_total_posterior_variance_mean:.4f}"
        )
        print(
            "  Codebook mean RMS:         "
            f"{validation_metrics.codebook_mean_rms:.4f}"
        )

    weighted_diagnostics = [
        (
            "Within-component W_q",
            validation_metrics.recognition_posterior_weighted_within_component_variance_mean,
        ),
        (
            "Between-observation B_q",
            validation_metrics.recognition_posterior_weighted_between_observation_variance_mean,
        ),
        (
            "Between-component C_q",
            validation_metrics.recognition_posterior_weighted_between_component_variance_mean,
        ),
        (
            "Conditional total W_q+B_q",
            validation_metrics.recognition_posterior_weighted_conditional_variance_mean,
        ),
        (
            "Marginal posterior total",
            validation_metrics.recognition_marginal_posterior_variance_mean,
        ),
    ]

    if weighted_diagnostics[0][1] is not None:
        print("\nPosterior-mass-weighted variance decomposition")

        for label, value in weighted_diagnostics:
            print(f"  {label:<32} {value:.4f}")

def print_component_diagnostics(
    validation_metrics: ValidationMetrics,
    *,
    categorical_prior: str = "learned",
) -> None:
    """Print hard assignments and aggregate posterior probabilities."""
    print(f"\n{'=' * 65}")
    print("Final component assignment diagnostics")

    print("\nHard assignment counts:")
    for component, count in enumerate(
        validation_metrics.hard_component_counts
    ):
        print(f"  Component {component:2d}: {count:5d}")

    print("\nAggregate posterior probabilities:")
    for component, probability in enumerate(
        validation_metrics.aggregate_posterior_probs
    ):
        print(f"  Component {component:2d}: {probability:.6f}")

    prior_label = (
        "\nPooled PixelCNN prior marginals:"
        if categorical_prior == "pixelcnn"
        else "\nPrior probabilities:"
    )
    print(prior_label)
    for component, probability in enumerate(validation_metrics.prior_probs):
        print(f"  Component {component:2d}: {probability:.6f}")


def save_history_json(
    path: Path,
    experiment_config: dict[str, Any],
    trainer: WakeSleepTrainer,
    validation_history: list[dict[str, Any]],
    best_validation_wake_loss: float,
    best_epoch: int,
    best_validation_mutual_information: float,
    best_mutual_information_epoch: int,
    best_validation_soft_commitment_mse_per_dimension: float,
    best_soft_commitment_epoch: int,
    best_validation_reconstruction_nll: float,
    best_reconstruction_nll_epoch: int,
    epoch_runtime_seconds: list[float | None] | None = None,
) -> None:
    """Atomically write human-readable training and validation history."""
    if len(trainer.history) != len(validation_history):
        raise ValueError(
            "Training and validation histories have different lengths."
        )

    runtime_history = _normalize_epoch_runtime_seconds(
        epoch_runtime_seconds,
        len(trainer.history),
    )
    epoch_records = [
        {
            "training": asdict(training_metrics),
            "validation": validation_metrics,
            "runtime_seconds": runtime_seconds,
        }
        for training_metrics, validation_metrics, runtime_seconds in zip(
            trainer.history,
            validation_history,
            runtime_history,
            strict=True,
        )
    ]

    measured_runtime = [
        seconds for seconds in runtime_history if seconds is not None
    ]
    total_runtime_seconds = sum(measured_runtime)
    runtime_summary = {
        "scope": (
            "Training and validation; excludes checkpoint serialization "
            "and diagnostic artifact generation."
        ),
        "total_training_validation_seconds": total_runtime_seconds,
        "mean_epoch_seconds": (
            total_runtime_seconds / len(measured_runtime)
            if measured_runtime
            else None
        ),
        "measured_epochs": len(measured_runtime),
        "unmeasured_epochs": len(runtime_history) - len(measured_runtime),
    }

    payload = {
        "experiment_config": experiment_config,
        "completed_epochs": len(trainer.history),
        "best_epoch": best_epoch,
        "best_validation_wake_loss": best_validation_wake_loss,
        "best_validation_mutual_information": (
            best_validation_mutual_information
        ),
        "best_mutual_information_epoch": best_mutual_information_epoch,
        "best_validation_soft_commitment_mse_per_dimension": (
            best_validation_soft_commitment_mse_per_dimension
        ),
        "best_soft_commitment_epoch": best_soft_commitment_epoch,
        "best_validation_reconstruction_nll": (
            best_validation_reconstruction_nll
        ),
        "best_reconstruction_nll_epoch": best_reconstruction_nll_epoch,
        "runtime_summary": runtime_summary,
        "epochs": epoch_records,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=2,
                allow_nan=False,
            )
            file.write("\n")

        temporary_path.replace(path)

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def save_component_digit_table(
    associations: ComponentDigitAssociations,
    path: Path,
    suffix: str,
    *,
    label_name: str = "digit",
) -> None:
    """Save component-to-label counts and conditional proportions as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)

    num_digits = associations.counts.shape[1]
    header = (
        ["component", "assigned_count"]
        + [f"{label_name}_{digit}_count" for digit in range(num_digits)]
        + [
            f"p_{label_name}_{digit}_given_component"
            for digit in range(num_digits)
        ]
    )

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)

        for component in range(associations.counts.shape[0]):
            counts = associations.counts[component].tolist()
            proportions = (
                associations.digit_given_component[component].tolist()
            )

            writer.writerow(
                [
                    component,
                    sum(counts),
                    *[int(value) for value in counts],
                    *[float(value) for value in proportions],
                ]
            )

    print(
        f"  {label_name.title()} associations ({suffix}): "
        f"{associations.num_samples} validation samples -> {path}"
    )
