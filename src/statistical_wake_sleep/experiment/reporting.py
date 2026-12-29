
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
from statistical_wake_sleep.experiment.config import ExperimentSettings
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import ObjectiveConfig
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


def _trainable_parameter_count(module: torch.nn.Module) -> int:
    """Return the number of parameters that currently require gradients."""
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def print_model_specifications(
    model: WakeSleepModel,
    settings: ExperimentSettings,
) -> None:
    """Print the instantiated model architecture and trainable parameter counts."""
    channels, height, width = settings.image_shape
    num_components = settings.num_components
    latent_dim = settings.latent_dim
    grid_shape = model.spatial_grid_shape
    is_spatial = settings.codebook_structure == "spatial"

    print("\nModel specifications")
    print(
        f"  Observation: {channels} x {height} x {width} "
        f"(D={settings.observation_dim})"
    )
    if settings.observation_model == "discretized_logistic":
        print(
            "  Input representation: 8-bit RGB mapped to [-1, 1]; "
            "256 levels/channel"
        )
    else:
        print("  Input representation: Bernoulli observations")

    print(
        f"  Latent code: {latent_dim} continuous dimensions; "
        f"{num_components} categorical components"
    )
    if is_spatial and grid_shape is not None:
        print(
            f"  Spatial layout: {grid_shape[0]} x {grid_shape[1]} "
            f"({model.num_latent_positions} positions, row-major)"
        )
        print(
            "  Gaussian codebook: shared diagonal Gaussians "
            f"({num_components} components x {latent_dim} dimensions)"
        )
    else:
        print(
            "  Gaussian codebook: diagonal Gaussians "
            f"({num_components} components x {latent_dim} dimensions)"
        )

    print("\nRecognition model q_phi(k, z | x)")
    if settings.recognition_architecture == "conv":
        encoder_description = (
            f"  Encoder: Conv2d {channels}->32->64, "
            "kernel 4 x 4, stride 2; "
            f"{model.recognition.conv_layers} convolutional layers total; "
            f"activation={settings.recognition_activation}"
        )
        if is_spatial and grid_shape is not None:
            print(encoder_description + f"; feature map 64 x {grid_shape[0]} x {grid_shape[1]}")
            print(
                "  Heads: 1 x 1 convolutions; "
                f"{num_components} categorical logits and "
                f"{num_components * latent_dim} means + "
                f"{num_components * latent_dim} raw variances per position"
            )
        else:
            print(
                encoder_description
                + "; followed by dense hidden dimensions "
                f"{settings.recognition_hidden_dims}"
            )
            print(
                "  Heads: dense categorical logits and component-conditioned "
                "Gaussian means/variances"
            )
    else:
        print(
            f"  Encoder: MLP {settings.observation_dim} -> "
            f"{' -> '.join(map(str, settings.recognition_hidden_dims))}; "
            f"activation={settings.recognition_activation}"
        )
        print(
            "  Heads: dense categorical logits and component-conditioned "
            "Gaussian means/variances"
        )
    print(
        "  Posterior: categorical q_phi(k | x) and "
        "component-conditioned diagonal Gaussian q_phi(z | x, k)"
    )

    print("\nGenerative model p(x, z, k)")
    if model.categorical_prior == "pixelcnn":
        prior = model.generative.spatial_prior
        block_label = "block" if prior.num_layers == 1 else "blocks"
        print(
            "  Categorical prior: row-major PixelCNN; "
            f"{prior.hidden_channels} hidden channels, "
            f"{prior.num_layers} masked residual {block_label} with SiLU, "
            f"{num_components} categories/site"
        )
    else:
        print(
            "  Categorical prior: "
            f"{model.categorical_prior} factorized prior"
        )

    decoder = model.generative.decoder
    decoder_block_label = (
        "block" if decoder.conv_layers == 1 else "blocks"
    )
    if settings.observation_model == "discretized_logistic":
        parameter_channels = 10 * settings.decoder_num_mixtures
        if is_spatial:
            print(
                "  Decoder: spatial convolutional RGB decoder; "
                f"latent map {latent_dim} x {grid_shape[0]} x {grid_shape[1]} "
                "-> Conv2d projection (64 channels) "
                f"-> {decoder.conv_layers} hidden convolutional {decoder_block_label} "
                "(first block upsamples to 32 channels; remaining blocks refine "
                "the 32-channel feature map) "
                f"-> {parameter_channels} output parameter channels; "
                f"activation={settings.decoder_activation}"
            )
        else:
            print(
                "  Decoder: convolutional RGB decoder; "
                f"{decoder.conv_layers} hidden convolutional {decoder_block_label}; "
                f"{parameter_channels} output parameter channels"
            )
        print(
            "  Observation likelihood: discretized mixture of logistics; "
            f"{settings.decoder_num_mixtures} mixtures/pixel, "
            "channel-coupled RGB, factorized over pixels, "
            "256-level discretization"
        )
    elif settings.decoder_architecture == "conv":
        if is_spatial and grid_shape is not None:
            print(
                "  Decoder: spatial convolutional Bernoulli decoder; "
                f"latent map {latent_dim} x {grid_shape[0]} x {grid_shape[1]} "
                "-> Conv2d projection (64 channels) "
                f"-> {decoder.conv_layers} hidden convolutional {decoder_block_label} "
                "(first block upsamples to 32 channels; remaining blocks refine "
                "the 32-channel feature map) "
                f"-> {channels} output channel(s); "
                f"activation={settings.decoder_activation}"
            )
        else:
            print(
                "  Decoder: convolutional Bernoulli decoder; "
                f"{decoder.conv_layers} hidden convolutional {decoder_block_label}; "
                f"{channels} output channel(s)"
            )
        print("  Observation likelihood: factorized Bernoulli")
    else:
        print(
            f"  Decoder: MLP {latent_dim} -> "
            f"{' -> '.join(map(str, settings.decoder_hidden_dims))} "
            f"-> {settings.observation_dim}; "
            f"activation={settings.decoder_activation}"
        )
        print("  Observation likelihood: factorized Bernoulli")

    recognition = model.recognition
    generative = model.generative
    encoder_parameters = _trainable_parameter_count(recognition.encoder)
    recognition_head_parameters = sum(
        _trainable_parameter_count(head)
        for head in (
            recognition.component_head,
            recognition.mean_head,
            recognition.raw_variance_head,
        )
    )
    decoder_parameters = _trainable_parameter_count(decoder)
    codebook_parameters = _trainable_parameter_count(generative.codebook)
    prior_parameters = (
        _trainable_parameter_count(generative.spatial_prior)
        if generative.spatial_prior is not None
        else 0
    )
    recognition_parameters = _trainable_parameter_count(recognition)
    generative_parameters = _trainable_parameter_count(generative)
    total_parameters = _trainable_parameter_count(model)

    print("\nTrainable parameters")
    print(f"  Recognition encoder:       {encoder_parameters:,}")
    print(f"  Recognition heads:         {recognition_head_parameters:,}")
    print(f"  Recognition total:         {recognition_parameters:,}")
    print(f"  Observation decoder:       {decoder_parameters:,}")
    print(f"  Gaussian codebook:         {codebook_parameters:,}")
    if generative.spatial_prior is not None:
        print(f"  PixelCNN categorical prior: {prior_parameters:,}")
    print(f"  Generative total:          {generative_parameters:,}")
    print(f"  Model total:               {total_parameters:,}")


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
        "Training generative objective": training_metrics.generative_objective,
        "Training recognition objective": training_metrics.recognition_objective,
        "Training Sleep moment-matching loss": (
            training_metrics.sleep_moment_matching_loss
        ),
        "Training Sleep moment-matching mean MSE": (
            training_metrics.sleep_moment_matching_mean_mse
        ),
        "Training Sleep moment-matching variance MSE": (
            training_metrics.sleep_moment_matching_variance_mse
        ),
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
        "Training shared-latent prior NLL": (
            training_metrics.wake_shared_latent_prior_nll
        ),
        "Training shared Gaussian posterior NLL": (
            training_metrics.sleep_shared_gaussian_posterior_nll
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


def print_objective_configuration(
    objective_config: ObjectiveConfig,
    *,
    shared_latent_enabled: bool = False,
) -> None:
    """Print configured objective weights, including disabled terms."""
    if not isinstance(shared_latent_enabled, bool):
        raise TypeError("shared_latent_enabled must be a boolean.")
    print("\nOptimization objective configuration")
    print("  Generative objective / Wake:")
    print(
        "    Decoder NLL:                       "
        f"{objective_config.wake.decoder_nll:g}"
    )
    print(
        "    Categorical prior NLL:             "
        f"{objective_config.wake.categorical_prior_nll:g}"
    )
    print(
        "    Gaussian codebook NLL:              "
        f"{objective_config.wake.codebook_nll:g}"
    )
    if shared_latent_enabled:
        print(
            "    Shared-latent prior NLL:            "
            f"{objective_config.wake.shared_latent_prior_nll:g}"
        )
    print("  Recognition objective / Sleep:")
    print(
        "    Categorical posterior NLL:         "
        f"{objective_config.sleep.categorical_posterior_nll:g}"
    )
    print(
        "    Conditional Gaussian posterior NLL:"
        f" {objective_config.sleep.conditional_gaussian_posterior_nll:g}"
    )
    if shared_latent_enabled:
        print(
            "    Shared Gaussian posterior NLL:     "
            f"{objective_config.sleep.shared_gaussian_posterior_nll:g}"
        )
    print(
        "    Aggregate moment matching:         "
        f"{objective_config.sleep.moment_matching:g}"
    )
    print(
        "    Moment variance coefficient:       "
        f"{objective_config.sleep.moment_matching_variance_weight:g}"
    )
    print("  Additional recognition objectives:")
    print(
        "    Mutual-information reward:         "
        f"{objective_config.recognition.mutual_information_reward:g}"
    )
    print(
        "    Categorical prior KL:               "
        f"{objective_config.recognition.categorical_prior_kl:g}"
    )
    print(
        "    Conditional codebook KL:            "
        f"{objective_config.recognition.conditional_codebook_kl:g}"
    )
    print(
        "    Soft commitment MSE:                "
        f"{objective_config.recognition.commitment_mse:g}"
    )
    print(
        "    Standard-normal KL:                 "
        f"{objective_config.recognition.standard_normal_kl:g}"
    )
    print("  Additional generative regularizers:")
    print(
        "    Categorical prior-to-uniform KL:    "
        f"{objective_config.generative_regularizers.categorical_prior_uniform_kl:g}"
    )
    print(
        "    Codebook-to-standard-normal KL:     "
        f"{objective_config.generative_regularizers.codebook_standard_normal_kl:g}"
    )


def _print_objective_contribution(
    name: str,
    raw_value: float,
    weight: float,
    *,
    sign: float = 1.0,
) -> None:
    """Print a raw metric, its configured weight, and its signed contribution."""
    contribution = sign * weight * raw_value
    print(
        f"  {name:<39} raw={raw_value:>12.6f}  "
        f"weight={weight:>8.4g}  contribution={contribution:>12.6f}"
    )


def print_epoch_metrics(
    training_metrics: EpochMetrics,
    validation_metrics: ValidationMetrics,
    *,
    categorical_prior: str = "learned",
    codebook_structure: str = "global",
    epoch_runtime_seconds: float | None = None,
    num_pixels: int = 784,
    num_latent_scalars: int | None = None,
    shared_latent_enabled: bool = False,
    objective_config: ObjectiveConfig | None = None,
) -> None:
    """Print training metrics, effective objectives, and validation metrics."""
    objective_config = objective_config or ObjectiveConfig()
    print(f"\n{'=' * 65}")
    print(f"Epoch {training_metrics.epoch}")
    if (
        isinstance(num_pixels, bool)
        or not isinstance(num_pixels, int)
        or num_pixels <= 0
    ):
        raise ValueError("num_pixels must be a positive integer.")
    if num_latent_scalars is not None and (
        isinstance(num_latent_scalars, bool)
        or not isinstance(num_latent_scalars, int)
        or num_latent_scalars <= 0
    ):
        raise ValueError("num_latent_scalars must be a positive integer.")
    if not isinstance(shared_latent_enabled, bool):
        raise TypeError("shared_latent_enabled must be a boolean.")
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
    print(
        "  Weighted Wake likelihood:  "
        f"{training_metrics.wake_loss:.6f}"
    )
    print(
        "  Weighted Sleep objective: "
        f"{training_metrics.sleep_loss:.6f}"
    )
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

    print("\nOptimization objectives (sample-weighted epoch means)")
    print(
        "  Generative objective:      "
        f"{training_metrics.generative_objective:.6f}"
    )
    print("  Generative contributions:")
    _print_objective_contribution(
        "Wake decoder NLL",
        training_metrics.wake_decoder_nll,
        objective_config.wake.decoder_nll,
    )
    _print_objective_contribution(
        "Wake categorical prior NLL",
        training_metrics.wake_categorical_prior_nll,
        objective_config.wake.categorical_prior_nll,
    )
    _print_objective_contribution(
        "Wake Gaussian codebook NLL",
        training_metrics.wake_codebook_nll,
        objective_config.wake.codebook_nll,
    )
    if shared_latent_enabled:
        _print_objective_contribution(
            "Wake shared-latent prior NLL",
            training_metrics.wake_shared_latent_prior_nll,
            objective_config.wake.shared_latent_prior_nll,
        )
    _print_objective_contribution(
        "Categorical prior-to-uniform KL",
        training_metrics.generative_categorical_prior_uniform_kl,
        objective_config.generative_regularizers.categorical_prior_uniform_kl,
    )
    _print_objective_contribution(
        "Codebook-to-standard-normal KL",
        training_metrics.generative_codebook_standard_normal_kl,
        objective_config.generative_regularizers.codebook_standard_normal_kl,
    )

    print(
        "  Recognition objective:    "
        f"{training_metrics.recognition_objective:.6f}"
    )
    print("  Recognition contributions:")
    _print_objective_contribution(
        "Sleep categorical posterior NLL",
        training_metrics.sleep_categorical_posterior_nll,
        objective_config.sleep.categorical_posterior_nll,
    )
    _print_objective_contribution(
        "Sleep conditional Gaussian NLL",
        training_metrics.sleep_conditional_gaussian_posterior_nll,
        objective_config.sleep.conditional_gaussian_posterior_nll,
    )
    if shared_latent_enabled:
        _print_objective_contribution(
            "Sleep shared Gaussian posterior NLL",
            training_metrics.sleep_shared_gaussian_posterior_nll,
            objective_config.sleep.shared_gaussian_posterior_nll,
        )
    _print_objective_contribution(
        "Sleep moment mean MSE",
        training_metrics.sleep_moment_matching_mean_mse,
        objective_config.sleep.moment_matching,
    )
    _print_objective_contribution(
        "Sleep moment variance MSE",
        training_metrics.sleep_moment_matching_variance_mse,
        objective_config.sleep.moment_matching
        * objective_config.sleep.moment_matching_variance_weight,
    )
    _print_objective_contribution(
        "Mutual-information reward",
        training_metrics.mutual_information,
        objective_config.recognition.mutual_information_reward,
        sign=-1.0,
    )
    _print_objective_contribution(
        "Categorical posterior-prior KL",
        training_metrics.recognition_categorical_prior_kl,
        objective_config.recognition.categorical_prior_kl,
    )
    _print_objective_contribution(
        "Conditional codebook KL",
        training_metrics.recognition_conditional_codebook_kl,
        objective_config.recognition.conditional_codebook_kl,
    )
    _print_objective_contribution(
        "Soft commitment MSE",
        training_metrics.recognition_soft_commitment_mse_per_dimension,
        objective_config.recognition.commitment_mse,
    )
    _print_objective_contribution(
        "Standard-normal posterior KL",
        training_metrics.recognition_standard_normal_kl,
        objective_config.recognition.standard_normal_kl,
    )

    if num_latent_scalars is not None:
        print("\nGaussian likelihood normalization")
        print(
            "  Latent scalars per observation: "
            f"{num_latent_scalars:,}"
        )
        print(
            "  Wake codebook NLL/scalar:       "
            f"{training_metrics.wake_codebook_nll / num_latent_scalars:.6f} nats"
        )
        print(
            "  Sleep conditional NLL/scalar:  "
            f"{training_metrics.sleep_conditional_gaussian_posterior_nll / num_latent_scalars:.6f} "
            "nats"
        )
        if shared_latent_enabled:
            print(
                "  Wake shared-prior NLL/scalar:  "
                f"{training_metrics.wake_shared_latent_prior_nll / num_latent_scalars:.6f} nats"
            )
            print(
                "  Sleep shared-posterior NLL/scalar: "
                f"{training_metrics.sleep_shared_gaussian_posterior_nll / num_latent_scalars:.6f} "
                "nats"
            )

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
