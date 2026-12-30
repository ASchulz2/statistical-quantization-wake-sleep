
"""Command-line interface for statistical Wake-Sleep experiments."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from statistical_wake_sleep.experiment.artifacts import (
    generate_experiment_artifacts,
)
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.config_io import load_experiment_config
from statistical_wake_sleep.experiment.runner import (
    ExperimentRun,
    run_experiment,
)
from statistical_wake_sleep.models.networks import (
    ACTIVATION_NAMES,
    ARCHITECTURE_NAMES,
    BIAS_INIT_NAMES,
    WEIGHT_INIT_NAMES,
)
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)


@dataclass(frozen=True, slots=True)
class ExperimentCLIConfig:
    """Parsed command-line configuration."""

    settings: ExperimentSettings
    options: ExperimentOptions
    checkpoint_root: Path


def positive_int(value: str) -> int:
    """Parse a positive integer argument."""
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from error

    if result <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")

    return result


def nonnegative_int(value: str) -> int:
    """Parse a nonnegative integer argument."""
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from error

    if result < 0:
        raise argparse.ArgumentTypeError("Value must be nonnegative.")

    return result


def nonnegative_float(value: str) -> float:
    """Parse a finite, nonnegative floating-point argument."""
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be a number."
        ) from error

    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError(
            "Value must be finite and nonnegative."
        )

    return result


def decay_float(value: str) -> float:
    """Parse an exponential decay in the interval [0, 1)."""
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be a number."
        ) from error

    if not math.isfinite(result) or not 0.0 <= result < 1.0:
        raise argparse.ArgumentTypeError(
            "Value must be finite and in [0, 1)."
        )

    return result


def positive_float(value: str) -> float:
    """Parse a positive, finite floating-point argument."""
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be a number."
        ) from error

    if not math.isfinite(result) or result <= 0.0:
        raise argparse.ArgumentTypeError(
            "Value must be positive and finite."
        )

    return result


def probability_float(value: str) -> float:
    """Parse a probability in the closed interval [0, 1]."""
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Value must be a number.") from error

    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise argparse.ArgumentTypeError("Value must be finite and in [0, 1].")

    return result


def build_parser() -> argparse.ArgumentParser:
    """Build the experiment command-line parser."""
    settings_defaults = ExperimentSettings()
    options_defaults = ExperimentOptions()
    objective_defaults = options_defaults.objective_config

    parser = argparse.ArgumentParser(
        description="Train a statistical Wake-Sleep image model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Load a versioned JSON experiment configuration. When used, only "
            "--resume or --restart may accompany it."
        ),
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest completed epoch.",
    )
    mode.add_argument(
        "--restart",
        action="store_true",
        help="Start a fresh experiment and replace existing checkpoints.",
    )

    # General experiment settings.
    parser.add_argument(
        "--dataset",
        choices=("MNIST", "FashionMNIST", "CIFAR10"),
        default=settings_defaults.dataset,
        help=(
            "Dataset used for training: MNIST, FashionMNIST, or native RGB CIFAR10."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=settings_defaults.data_dir,
        help="Dataset directory (default: data).",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("checkpoints"),
        help="Root directory for experiment checkpoints.",
    )
    parser.add_argument(
        "--seed",
        type=nonnegative_int,
        default=settings_defaults.seed,
        help=f"Random seed (default: {settings_defaults.seed}).",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=settings_defaults.batch_size,
        help=f"Training batch size (default: {settings_defaults.batch_size}).",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=settings_defaults.validation_fraction,
        help=(
            "Fraction of the training split reserved for validation "
            f"(default: {settings_defaults.validation_fraction})."
        ),
    )
    parser.add_argument(
        "--horizontal-flip-probability",
        type=probability_float,
        default=settings_defaults.horizontal_flip_probability,
        help="Training-only probability of applying a horizontal flip (default: 0).",
    )
    parser.add_argument(
        "--random-crop-padding",
        type=nonnegative_int,
        default=settings_defaults.random_crop_padding,
        help=(
            "Training-only reflection padding for random crops, in pixels "
            "(default: 0, disabled)."
        ),
    )
    parser.add_argument(
        "--num-posterior-samples",
        type=positive_int,
        default=settings_defaults.num_posterior_samples,
        help=(
            "Posterior samples per observation during validation "
            f"(default: {settings_defaults.num_posterior_samples})."
        ),
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=settings_defaults.download,
        help="Allow downloading the selected dataset if it is not present.",
    )

    # Training and objective settings.
    parser.add_argument(
        "--epochs",
        type=positive_int,
        default=options_defaults.epochs,
        help=(
            "Total target number of epochs, not additional epochs "
            f"(default: {options_defaults.epochs})."
        ),
    )
    parser.add_argument(
        "--warmup-epochs",
        type=nonnegative_int,
        default=options_defaults.warmup_epochs,
        help=(
            "Number of reconstruction warm-up epochs before Wake-Sleep "
            "training (0 disables warm-up)."
        ),
    )
    parser.add_argument(
        "--warmup-reconstruction-weight",
        type=nonnegative_float,
        default=options_defaults.warmup_reconstruction_weight,
        help="Weight of the real-data reconstruction NLL during warm-up.",
    )
    parser.add_argument(
        "--warmup-conditional-codebook-kl-weight",
        type=nonnegative_float,
        default=options_defaults.warmup_conditional_codebook_kl_weight,
        help="Weight of the recognition conditional codebook KL during warm-up.",
    )
    parser.add_argument(
        "--warmup-commitment-mse-weight",
        type=nonnegative_float,
        default=options_defaults.warmup_commitment_mse_weight,
        help="Weight of the recognition soft-commitment MSE during warm-up.",
    )
    parser.add_argument(
        "--warmup-shared-latent-kl-weight",
        type=nonnegative_float,
        default=options_defaults.warmup_shared_latent_kl_weight,
        help="Weight of KL(q(u|x) || N(0,I)) during shared-latent warm-up.",
    )
    parser.add_argument(
        "--warmup-mutual-information-weight",
        type=nonnegative_float,
        default=options_defaults.warmup_mutual_information_weight,
        help="Warm-up MI reward weight (default: reuse --mutual-information-weight).",
    )
    parser.add_argument(
        "--categorical-prior",
        choices=("learned", "uniform", "pixelcnn"),
        default=None,
        help="Categorical prior: learned/uniform factorized or spatial PixelCNN.",
    )
    parser.add_argument(
        "--mutual-information-weight",
        type=nonnegative_float,
        default=options_defaults.mutual_information_weight,
        help=(
            "Weight beta in the recognition objective "
            "L_sleep - beta * I_q(X;K)."
        ),
    )
    parser.add_argument(
        "--wake-decoder-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.wake.decoder_nll,
        help="Weight of the decoder negative log-likelihood in the Wake objective.",
    )
    parser.add_argument(
        "--wake-categorical-prior-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.wake.categorical_prior_nll,
        help="Weight of the categorical prior negative log-likelihood in Wake.",
    )
    parser.add_argument(
        "--wake-codebook-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.wake.codebook_nll,
        help="Weight of the Gaussian codebook negative log-likelihood in Wake.",
    )
    parser.add_argument(
        "--wake-shared-latent-prior-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.wake.shared_latent_prior_nll,
        help="Weight of the shared spatial latent prior NLL in Wake.",
    )
    parser.add_argument(
        "--sleep-categorical-posterior-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.sleep.categorical_posterior_nll,
        help="Weight of the categorical posterior term in Sleep.",
    )
    parser.add_argument(
        "--sleep-conditional-gaussian-posterior-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.sleep.conditional_gaussian_posterior_nll,
        help="Weight of the conditional Gaussian posterior term in Sleep.",
    )
    parser.add_argument(
        "--sleep-shared-gaussian-posterior-nll-weight",
        type=nonnegative_float,
        default=objective_defaults.sleep.shared_gaussian_posterior_nll,
        help="Weight of the shared Gaussian posterior term in Sleep.",
    )
    parser.add_argument(
        "--sleep-moment-matching-weight",
        type=nonnegative_float,
        default=objective_defaults.sleep.moment_matching,
        help="Outer weight of the aggregate Sleep moment-matching objective.",
    )
    parser.add_argument(
        "--sleep-moment-matching-variance-weight",
        type=nonnegative_float,
        default=objective_defaults.sleep.moment_matching_variance_weight,
        help="Relative weight of the variance MSE within Sleep moment matching.",
    )

    parser.add_argument(
        "--codebook-update",
        choices=("gradient", "online-moments"),
        default=options_defaults.codebook_update,
        help="Gaussian codebook update strategy.",
    )
    parser.add_argument(
        "--online-moments-decay",
        type=decay_float,
        default=options_defaults.online_moments_decay,
        help="EMA decay per reference batch for online codebook moments.",
    )
    parser.add_argument(
        "--online-moments-min-effective-mass",
        type=positive_float,
        default=options_defaults.online_moments_min_effective_mass,
        help="Minimum effective assignment mass required to update a component.",
    )
    parser.add_argument(
        "--online-moments-variance-epsilon",
        type=positive_float,
        default=options_defaults.online_moments_variance_epsilon,
        help="Positive variance margin above the codebook variance floor.",
    )
    parser.add_argument(
        "--wake-codebook-estimator",
        choices=("sampled", "posterior", "analytic", "disabled"),
        default=options_defaults.wake_codebook_estimator,
        help=(
            "Wake codebook estimator: sampled, posterior expectation "
            "(analytic is a backward-compatible alias), or disabled."
        ),
    )
    parser.add_argument(
        "--sleep-component-sampling",
        choices=("standard", "stratified"),
        default=options_defaults.sleep_component_sampling,
        help="Sleep component sampling strategy.",
    )
    parser.add_argument(
        "--sleep-diagnostics-decay",
        type=decay_float,
        default=options_defaults.sleep_diagnostics_decay,
        help="EMA decay per reference batch for Sleep moment diagnostics.",
    )
    parser.add_argument(
        "--sleep-diagnostics-min-effective-mass",
        type=positive_float,
        default=options_defaults.sleep_diagnostics_min_effective_mass,
        help="Minimum component mass used in Sleep EMA moment comparisons.",
    )
    parser.add_argument(
        "--conditional-codebook-kl-weight",
        type=nonnegative_float,
        default=objective_defaults.recognition.conditional_codebook_kl,
        help=(
            "Weight of the conditional Gaussian codebook KL "
            "in the recognition objective."
        ),
    )
    parser.add_argument(
        "--commitment-mse-weight",
        type=nonnegative_float,
        default=objective_defaults.recognition.commitment_mse,
        help=(
            "Weight of the soft commitment MSE per latent dimension "
            "in the recognition objective."
        ),
    )
    parser.add_argument(
        "--shared-latent-kl-weight",
        type=nonnegative_float,
        default=objective_defaults.recognition.shared_latent_kl,
        help=(
            "Weight of KL(q(u|x) || N(0,I)) in the recognition objective; "
            "requires --shared-latent."
        ),
    )
    parser.add_argument(
        "--categorical-prior-uniform-kl-weight",
        type=nonnegative_float,
        default=objective_defaults.generative_regularizers.categorical_prior_uniform_kl,
        help="Weight of KL(p_pi || Uniform) in the generative objective.",
    )
    parser.add_argument(
        "--codebook-standard-normal-kl-weight",
        type=nonnegative_float,
        default=objective_defaults.generative_regularizers.codebook_standard_normal_kl,
        help="Weight of the codebook KL to a standard normal reference.",
    )
    parser.add_argument(
        "--learning-rate",
        type=positive_float,
        default=settings_defaults.learning_rate,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--num-components",
        type=positive_int,
        default=None,
        help=(
            "Number of categorical codebook components "
            "(default: 32 for MNIST/Fashion-MNIST, 64 for CIFAR10)."
        ),
    )
    parser.add_argument(
        "--latent-dim",
        type=positive_int,
        default=None,
        help=(
            "Gaussian codebook channel dimension. For spatial convolutional "
            "models, defaults to the recognition bottleneck and must match "
            "the decoder bottleneck input channels."
        ),
    )
    parser.add_argument(
        "--codebook-structure",
        choices=("global", "spatial"),
        default=None,
        help="Latent/codebook structure: one global assignment or a spatial grid.",
    )
    parser.add_argument(
        "--spatial-grid-size",
        type=positive_int,
        default=None,
        help=(
            "Side length of the square spatial latent grid. Intermediate encoder scales "
            "halve the image; the final transition reaches this exact grid, "
            "where generation starts."
        ),
    )
    parser.add_argument(
        "--prior-hidden-channels",
        type=positive_int,
        default=settings_defaults.prior_hidden_channels,
        help="Hidden channels in the spatial PixelCNN categorical prior.",
    )
    parser.add_argument(
        "--shared-latent",
        action="store_true",
        default=settings_defaults.shared_latent,
        help=(
            "Enable a shared spatial Gaussian latent field and conditional "
            "PixelCNN prior. Requires a spatial codebook."
        ),
    )
    parser.add_argument(
        "--pixelcnn-condition-on-shared-latents",
        action=argparse.BooleanOptionalAction,
        default=settings_defaults.pixelcnn_condition_on_shared_latents,
        help=(
            "Condition the PixelCNN categorical prior on the complete shared "
            "latent field (disable for the unconditional-prior ablation)."
        ),
    )
    parser.add_argument(
        "--shared-conditioning-layers",
        type=positive_int,
        default=settings_defaults.shared_conditioning_layers,
        help=(
            "Number of unmasked 3x3 convolution layers in the shared-latent "
            "conditioning pathways."
        ),
    )
    parser.add_argument(
        "--prior-layers",
        type=positive_int,
        default=settings_defaults.prior_layers,
        help="Number of masked residual convolution layers in the PixelCNN prior.",
    )
    parser.add_argument(
        "--decoder-hidden-dims",
        type=positive_int,
        nargs="+",
        default=settings_defaults.decoder_hidden_dims,
        help="Decoder hidden-layer dimensions.",
    )
    parser.add_argument(
        "--decoder-architecture",
        choices=("mlp", "conv"),
        default=None,
        help="Decoder architecture: MLP or convolutional image decoder.",
    )
    parser.add_argument(
        "--decoder-conv-layers",
        type=positive_int,
        default=settings_defaults.decoder_conv_layers,
        help=(
            "Legacy number of decoder convolutional blocks for global-latent "
            "convolutional decoders. Spatial decoders derive their upsampling "
            "depth from the image and latent-grid sizes."
        ),
    )
    parser.add_argument(
        "--decoder-conv-channels",
        type=positive_int,
        nargs="+",
        default=None,
        help=(
            "Spatial decoder channel widths, one width per scale from the "
            "latent-grid bottleneck to image resolution. For global decoders, "
            "the legacy projection-plus-block schedule is used."
        ),
    )
    parser.add_argument(
        "--decoder-convs-per-scale",
        type=positive_int,
        default=settings_defaults.decoder_convs_per_scale,
        help="Number of plain, non-residual convolutions at each decoder scale.",
    )
    parser.add_argument(
        "--decoder-conv-kernel-size",
        type=positive_int,
        default=settings_defaults.decoder_conv_kernel_size,
        help="Odd convolution kernel size used throughout the spatial decoder.",
    )
    parser.add_argument(
        "--decoder-upsampling-mode",
        choices=("nearest", "bilinear"),
        default=settings_defaults.decoder_upsampling_mode,
        help="Interpolation mode used before each decoder upsampling block.",
    )
    parser.add_argument(
        "--num-mixtures",
        type=positive_int,
        default=settings_defaults.decoder_num_mixtures,
        help=(
            "Number of logistic mixture components per RGB pixel "
            f"(default: {settings_defaults.decoder_num_mixtures})."
        ),
    )
    parser.add_argument(
        "--recognition-hidden-dims",
        type=positive_int,
        nargs="+",
        default=settings_defaults.recognition_hidden_dims,
        help="Recognition hidden-layer dimensions.",
    )
    # Recognition network configuration.
    parser.add_argument(
        "--recognition-architecture",
        choices=ARCHITECTURE_NAMES,
        default=None,
        help="Recognition encoder architecture: mlp or conv.",
    )
    parser.add_argument(
        "--recognition-conv-layers",
        type=positive_int,
        default=settings_defaults.recognition_conv_layers,
        help=(
            "Legacy convolution count for global-latent convolutional encoders. "
            "For spatial encoders, the number of downsampling stages is derived "
            "from image size and --spatial-grid-size."
        ),
    )
    parser.add_argument(
        "--recognition-conv-channels",
        type=positive_int,
        nargs="+",
        default=None,
        help=(
            "Spatial recognition channel widths, one width per scale from "
            "image resolution to the latent-grid bottleneck. For global encoders, "
            "one width per legacy convolution is used."
        ),
    )
    parser.add_argument(
        "--recognition-convs-per-scale",
        type=positive_int,
        default=settings_defaults.recognition_convs_per_scale,
        help="Number of plain, non-residual convolutions at each recognition scale.",
    )
    parser.add_argument(
        "--recognition-conv-kernel-size",
        type=positive_int,
        default=settings_defaults.recognition_conv_kernel_size,
        help="Odd convolution kernel size used throughout the spatial encoder.",
    )
    parser.add_argument(
        "--recognition-downsampling-mode",
        choices=("strided_conv", "max_pool"),
        default=settings_defaults.recognition_downsampling_mode,
        help=(
            "Downsampling operation used between recognition scales. For a final "
            "non-halving transition, the selected average/max adaptive pool "
            "targets the exact latent-grid size."
        ),
    )
    parser.add_argument(
        "--recognition-activation",
        choices=ACTIVATION_NAMES,
        default=settings_defaults.recognition_activation,
    )
    parser.add_argument(
        "--recognition-weight-init",
        choices=WEIGHT_INIT_NAMES,
        default=settings_defaults.recognition_weight_init,
    )
    parser.add_argument(
        "--recognition-bias-init",
        choices=BIAS_INIT_NAMES,
        default=settings_defaults.recognition_bias_init,
    )
    parser.add_argument(
        "--recognition-bias-value",
        type=float,
        default=settings_defaults.recognition_bias_value,
    )
    parser.add_argument(
        "--recognition-negative-slope",
        type=nonnegative_float,
        default=settings_defaults.recognition_negative_slope,
    )
    parser.add_argument(
        "--recognition-head-weight-init",
        choices=WEIGHT_INIT_NAMES,
        default=settings_defaults.recognition_head_weight_init,
    )
    parser.add_argument(
        "--recognition-head-bias-init",
        choices=BIAS_INIT_NAMES,
        default=settings_defaults.recognition_head_bias_init,
    )
    parser.add_argument(
        "--recognition-head-bias-value",
        type=float,
        default=settings_defaults.recognition_head_bias_value,
    )

    # Generative decoder configuration.
    parser.add_argument(
        "--decoder-activation",
        choices=ACTIVATION_NAMES,
        default=settings_defaults.decoder_activation,
    )
    parser.add_argument(
        "--decoder-weight-init",
        choices=WEIGHT_INIT_NAMES,
        default=settings_defaults.decoder_weight_init,
    )
    parser.add_argument(
        "--decoder-bias-init",
        choices=BIAS_INIT_NAMES,
        default=settings_defaults.decoder_bias_init,
    )
    parser.add_argument(
        "--decoder-bias-value",
        type=float,
        default=settings_defaults.decoder_bias_value,
    )
    parser.add_argument(
        "--decoder-negative-slope",
        type=nonnegative_float,
        default=settings_defaults.decoder_negative_slope,
    )
    parser.add_argument(
        "--decoder-output-weight-init",
        choices=WEIGHT_INIT_NAMES,
        default=settings_defaults.decoder_output_weight_init,
    )
    parser.add_argument(
        "--decoder-output-bias-init",
        choices=BIAS_INIT_NAMES,
        default=settings_defaults.decoder_output_bias_init,
    )
    parser.add_argument(
        "--decoder-output-bias-value",
        type=float,
        default=settings_defaults.decoder_output_bias_value,
    )

    return parser


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> ExperimentCLIConfig:
    """Parse arguments and construct validated experiment dataclasses."""
    parser = build_parser()
    raw_arguments = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_arguments)
    if args.config is not None:
        allowed_options = {"--config", "--resume", "--restart"}
        unsupported = [
            token
            for token in raw_arguments
            if token.startswith("-")
            and token.split("=", maxsplit=1)[0] not in allowed_options
        ]
        if unsupported:
            parser.error(
                "--config cannot be combined with individual experiment options; "
                "edit the JSON file instead. Allowed lifecycle flags: "
                "--resume and --restart."
            )
        try:
            document = load_experiment_config(
                args.config,
                base_dir=Path.cwd(),
            )
            options = replace(
                document.options,
                resume=args.resume,
                restart=args.restart,
            )
        except (FileNotFoundError, TypeError, ValueError) as error:
            parser.error(str(error))
        return ExperimentCLIConfig(
            settings=document.settings,
            options=options,
            checkpoint_root=document.checkpoint_root,
        )

    settings_defaults = ExperimentSettings()
    options_defaults = ExperimentOptions()

    is_cifar10 = args.dataset == "CIFAR10"
    default_num_components = 64 if is_cifar10 else settings_defaults.num_components
    default_codebook_structure = (
        "spatial"
        if is_cifar10 or args.shared_latent
        else settings_defaults.codebook_structure
    )
    default_recognition_architecture = (
        "conv"
        if is_cifar10 or args.shared_latent
        else settings_defaults.recognition_architecture
    )
    default_decoder_architecture = (
        "conv"
        if is_cifar10 or args.shared_latent
        else settings_defaults.decoder_architecture
    )
    default_categorical_prior = (
        "pixelcnn"
        if is_cifar10 or args.shared_latent
        else options_defaults.categorical_prior
    )

    try:
        settings = ExperimentSettings(
            dataset=args.dataset,
            data_dir=args.data_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            num_components=(
                default_num_components
                if args.num_components is None
                else args.num_components
            ),
            latent_dim=args.latent_dim,
            observation_dim=3072 if is_cifar10 else settings_defaults.observation_dim,
            decoder_hidden_dims=tuple(args.decoder_hidden_dims),
            decoder_architecture=(
                default_decoder_architecture
                if args.decoder_architecture is None
                else args.decoder_architecture
            ),
            codebook_structure=(
                default_codebook_structure
                if args.codebook_structure is None
                else args.codebook_structure
            ),
            spatial_grid_size=args.spatial_grid_size,
            observation_model=(
                "discretized_logistic" if is_cifar10 else "bernoulli"
            ),
            decoder_num_mixtures=args.num_mixtures,
            prior_hidden_channels=args.prior_hidden_channels,
            prior_layers=args.prior_layers,
            recognition_conv_layers=args.recognition_conv_layers,
            decoder_conv_layers=args.decoder_conv_layers,
            recognition_conv_channels=(
                None
                if args.recognition_conv_channels is None
                else tuple(args.recognition_conv_channels)
            ),
            decoder_conv_channels=(
                None
                if args.decoder_conv_channels is None
                else tuple(args.decoder_conv_channels)
            ),
            recognition_convs_per_scale=args.recognition_convs_per_scale,
            recognition_conv_kernel_size=args.recognition_conv_kernel_size,
            recognition_downsampling_mode=args.recognition_downsampling_mode,
            decoder_convs_per_scale=args.decoder_convs_per_scale,
            decoder_conv_kernel_size=args.decoder_conv_kernel_size,
            decoder_upsampling_mode=args.decoder_upsampling_mode,
            shared_latent=args.shared_latent,
            pixelcnn_condition_on_shared_latents=(
                args.pixelcnn_condition_on_shared_latents
            ),
            shared_conditioning_layers=args.shared_conditioning_layers,
            recognition_hidden_dims=tuple(args.recognition_hidden_dims),
            validation_fraction=args.validation_fraction,
            num_posterior_samples=args.num_posterior_samples,
            download=args.download,
            horizontal_flip_probability=args.horizontal_flip_probability,
            random_crop_padding=args.random_crop_padding,
            recognition_architecture=(
                default_recognition_architecture
                if args.recognition_architecture is None
                else args.recognition_architecture
            ),
            recognition_activation=args.recognition_activation,
            recognition_weight_init=args.recognition_weight_init,
            recognition_bias_init=args.recognition_bias_init,
            recognition_bias_value=args.recognition_bias_value,
            recognition_negative_slope=args.recognition_negative_slope,
            recognition_head_weight_init=args.recognition_head_weight_init,
            recognition_head_bias_init=args.recognition_head_bias_init,
            recognition_head_bias_value=args.recognition_head_bias_value,

            decoder_activation=args.decoder_activation,
            decoder_weight_init=args.decoder_weight_init,
            decoder_bias_init=args.decoder_bias_init,
            decoder_bias_value=args.decoder_bias_value,
            decoder_negative_slope=args.decoder_negative_slope,
            decoder_output_weight_init=args.decoder_output_weight_init,
            decoder_output_bias_init=args.decoder_output_bias_init,
            decoder_output_bias_value=args.decoder_output_bias_value,
        )

        objective_config = ObjectiveConfig(
            wake=WakeLossWeights(
                decoder_nll=args.wake_decoder_nll_weight,
                categorical_prior_nll=(
                    args.wake_categorical_prior_nll_weight
                ),
                codebook_nll=args.wake_codebook_nll_weight,
                shared_latent_prior_nll=(
                    args.wake_shared_latent_prior_nll_weight
                ),
            ),
            sleep=SleepLossWeights(
                categorical_posterior_nll=(
                    args.sleep_categorical_posterior_nll_weight
                ),
                conditional_gaussian_posterior_nll=(
                    args.sleep_conditional_gaussian_posterior_nll_weight
                ),
                shared_gaussian_posterior_nll=(
                    args.sleep_shared_gaussian_posterior_nll_weight
                ),
                moment_matching=args.sleep_moment_matching_weight,
                moment_matching_variance_weight=(
                    args.sleep_moment_matching_variance_weight
                ),
            ),
            recognition=RecognitionObjectiveWeights(
                mutual_information_reward=args.mutual_information_weight,
                conditional_codebook_kl=(
                    args.conditional_codebook_kl_weight
                ),
                commitment_mse=args.commitment_mse_weight,
                shared_latent_kl=args.shared_latent_kl_weight,
            ),
            generative_regularizers=GenerativeRegularizerWeights(
                categorical_prior_uniform_kl=(
                    args.categorical_prior_uniform_kl_weight
                ),
                codebook_standard_normal_kl=(
                    args.codebook_standard_normal_kl_weight
                ),
            ),
        )

        options = ExperimentOptions(
            epochs=args.epochs,
            resume=args.resume,
            restart=args.restart,
            categorical_prior=(
                default_categorical_prior
                if args.categorical_prior is None
                else args.categorical_prior
            ),
            objective_config=objective_config,
            warmup_epochs=args.warmup_epochs,
            warmup_reconstruction_weight=args.warmup_reconstruction_weight,
            warmup_conditional_codebook_kl_weight=(
                args.warmup_conditional_codebook_kl_weight
            ),
            warmup_commitment_mse_weight=args.warmup_commitment_mse_weight,
            warmup_shared_latent_kl_weight=(
                args.warmup_shared_latent_kl_weight
            ),
            warmup_mutual_information_weight=args.warmup_mutual_information_weight,
            wake_codebook_estimator=args.wake_codebook_estimator,
            codebook_update=args.codebook_update,
            online_moments_decay=args.online_moments_decay,
            online_moments_min_effective_mass=(
                args.online_moments_min_effective_mass
            ),
            online_moments_variance_epsilon=(
                args.online_moments_variance_epsilon
            ),
            sleep_component_sampling=args.sleep_component_sampling,
            sleep_diagnostics_decay=args.sleep_diagnostics_decay,
            sleep_diagnostics_min_effective_mass=(
                args.sleep_diagnostics_min_effective_mass
            ),
        )
        if (
            options.objective_config.recognition.shared_latent_kl > 0.0
            and not settings.shared_latent
        ):
            parser.error("--shared-latent-kl-weight requires --shared-latent.")

    except (TypeError, ValueError) as error:
        parser.error(str(error))

    if (
        options.categorical_prior == "pixelcnn"
        and settings.codebook_structure != "spatial"
    ):
        parser.error("--categorical-prior pixelcnn requires --codebook-structure spatial.")

    if settings.shared_latent and options.categorical_prior != "pixelcnn":
        parser.error(
            "--shared-latent currently requires --categorical-prior pixelcnn."
        )

    return ExperimentCLIConfig(
        settings=settings,
        options=options,
        checkpoint_root=args.checkpoint_root,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run training and generate the supported diagnostic artifacts."""
    config = parse_arguments(argv)

    run: ExperimentRun = run_experiment(
        options=config.options,
        settings=config.settings,
        checkpoint_root=config.checkpoint_root,
    )

    generate_experiment_artifacts(run)

    print("\nExperiment completed successfully.")
