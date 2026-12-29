
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from statistical_wake_sleep.models.decoder import (
    DECODER_ARCHITECTURES,
    DecoderArchitecture,
)
from statistical_wake_sleep.models.image_geometry import spatial_downsampling_stages
from statistical_wake_sleep.models.multiscale import default_multiscale_channels
from statistical_wake_sleep.models.networks import (
    ACTIVATION_NAMES,
    ARCHITECTURE_NAMES,
    BIAS_INIT_NAMES,
    WEIGHT_INIT_NAMES,
    ActivationName,
    ArchitectureName,
    BiasInitName,
    WeightInitName,
)
from statistical_wake_sleep.objectives import ObjectiveConfig

CategoricalPrior = Literal["learned", "uniform", "pixelcnn"]

WakeCodebookEstimator = Literal[
    "sampled", "posterior", "analytic", "disabled"
]
CodebookUpdateMode = Literal["gradient", "online-moments"]
SleepComponentSampling = Literal["standard", "stratified"]


@dataclass(frozen=True, slots=True)
class ExperimentSettings:
    """Fixed architectural and dataset settings for an experiment."""

    dataset: Literal["MNIST", "FashionMNIST", "CIFAR10"] = "MNIST"
    data_dir: Path = Path("data")
    seed: int = 42
    batch_size: int = 128
    validation_fraction: float = 0.2
    num_workers: int = 0

    num_components: int | None = None
    latent_dim: int | None = None
    observation_dim: int | None = None

    learning_rate: float = 1e-3
    decoder_hidden_dims: tuple[int, ...] = (256, 512)
    recognition_hidden_dims: tuple[int, ...] = (512, 256)
    num_posterior_samples: int = 2

    download: bool = True

    # Recognition network
    recognition_architecture: ArchitectureName | None = None
    recognition_activation: ActivationName = "relu"
    recognition_weight_init: WeightInitName = "default"
    recognition_bias_init: BiasInitName = "default"
    recognition_bias_value: float = 0.0
    recognition_negative_slope: float = 0.01

    recognition_head_weight_init: WeightInitName = "default"
    recognition_head_bias_init: BiasInitName = "default"
    recognition_head_bias_value: float = 0.0

    # Generative decoder
    decoder_activation: ActivationName = "relu"
    decoder_weight_init: WeightInitName = "default"
    decoder_bias_init: BiasInitName = "default"
    decoder_bias_value: float = 0.0
    decoder_negative_slope: float = 0.01

    decoder_output_weight_init: WeightInitName = "default"
    decoder_output_bias_init: BiasInitName = "default"
    decoder_output_bias_value: float = 0.0

    # Kept at the end to preserve the positional order of existing settings.
    decoder_architecture: DecoderArchitecture | None = None
    codebook_structure: str | None = None
    prior_hidden_channels: int = 32
    prior_layers: int = 5
    observation_model: Literal["bernoulli", "discretized_logistic"] | None = None
    decoder_num_mixtures: int = 5
    recognition_conv_layers: int = 2
    decoder_conv_layers: int = 1
    spatial_grid_size: int | None = None
    horizontal_flip_probability: float = 0.0
    random_crop_padding: int = 0
    recognition_conv_channels: tuple[int, ...] | None = None
    decoder_conv_channels: tuple[int, ...] | None = None
    recognition_convs_per_scale: int = 1
    recognition_conv_kernel_size: int = 3
    recognition_downsampling_mode: Literal["strided_conv", "max_pool"] = "strided_conv"
    decoder_convs_per_scale: int = 1
    decoder_conv_kernel_size: int = 3
    decoder_upsampling_mode: Literal["nearest", "bilinear"] = "nearest"
    shared_latent: bool = False
    pixelcnn_condition_on_shared_latents: bool = True
    shared_conditioning_layers: int = 4

    def __post_init__(self) -> None:
        if self.dataset not in {"MNIST", "FashionMNIST", "CIFAR10"}:
            raise ValueError(
                "dataset must be MNIST, FashionMNIST, or CIFAR10."
            )

        is_cifar10 = self.dataset == "CIFAR10"
        dataset_defaults = {
            "num_components": 64 if is_cifar10 else 32,
            "observation_dim": 3072 if is_cifar10 else 784,
            "recognition_architecture": "conv" if is_cifar10 else "mlp",
            "decoder_architecture": "conv" if is_cifar10 else "mlp",
            "codebook_structure": "spatial" if is_cifar10 else "global",
        }
        for name, default in dataset_defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)

        if self.observation_model is None:
            object.__setattr__(
                self,
                "observation_model",
                (
                    "discretized_logistic"
                    if self.dataset == "CIFAR10"
                    else "bernoulli"
                ),
            )
        if self.observation_model not in {
            "bernoulli",
            "discretized_logistic",
        }:
            raise ValueError("Invalid observation_model.")

        if (
            isinstance(self.decoder_num_mixtures, bool)
            or not isinstance(self.decoder_num_mixtures, int)
            or self.decoder_num_mixtures <= 0
        ):
            raise ValueError("decoder_num_mixtures must be a positive integer.")

        if self.codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if not isinstance(self.shared_latent, bool):
            raise TypeError("shared_latent must be a boolean.")
        if not isinstance(self.pixelcnn_condition_on_shared_latents, bool):
            raise TypeError(
                "pixelcnn_condition_on_shared_latents must be a boolean."
            )
        if self.shared_latent and self.codebook_structure != "spatial":
            raise ValueError(
                "shared_latent requires codebook_structure='spatial'."
            )
        if self.codebook_structure == "spatial":
            grid_size = self.spatial_grid_size
            if grid_size is None:
                grid_size = self.image_shape[1] // 4
                object.__setattr__(self, "spatial_grid_size", grid_size)
            elif (
                isinstance(grid_size, bool)
                or not isinstance(grid_size, int)
                or grid_size <= 0
            ):
                raise ValueError("spatial_grid_size must be a positive integer.")
        elif self.spatial_grid_size is not None:
            raise ValueError(
                "spatial_grid_size can only be set for a spatial codebook."
            )
        for name in (
            "prior_hidden_channels",
            "prior_layers",
            "recognition_conv_layers",
            "decoder_conv_layers",
            "shared_conditioning_layers",
            "recognition_convs_per_scale",
            "decoder_convs_per_scale",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        for name in (
            "recognition_conv_kernel_size",
            "decoder_conv_kernel_size",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value % 2 == 0
            ):
                raise ValueError(f"{name} must be a positive odd integer.")

        if self.recognition_downsampling_mode not in {
            "strided_conv",
            "max_pool",
        }:
            raise ValueError(
                "recognition_downsampling_mode must be 'strided_conv' or 'max_pool'."
            )
        if self.decoder_upsampling_mode not in {"nearest", "bilinear"}:
            raise ValueError(
                "decoder_upsampling_mode must be 'nearest' or 'bilinear'."
            )

        if self.codebook_structure == "spatial":
            spatial_shape = (self.spatial_grid_size, self.spatial_grid_size)
            num_downsampling_stages = spatial_downsampling_stages(
                self.image_shape,
                spatial_shape,
            )
            num_spatial_scales = num_downsampling_stages + 1
            recognition_default_channels = default_multiscale_channels(
                num_spatial_scales
            )
            decoder_default_channels = tuple(
                reversed(recognition_default_channels)
            )
            recognition_expected_channels = num_spatial_scales
            decoder_expected_channels = num_spatial_scales
        else:
            num_downsampling_stages = None
            if (
                self.recognition_architecture == "conv"
                and self.recognition_conv_layers < 2
            ):
                raise ValueError(
                    "recognition_conv_layers must be at least two for a global "
                    "convolutional recognition encoder."
                )
            recognition_default_channels = (
                (32, 64) + (64,) * (self.recognition_conv_layers - 2)
                if self.recognition_conv_layers >= 2
                else (32,) * self.recognition_conv_layers
            )
            decoder_default_channels = (
                (64,) + (32,) * self.decoder_conv_layers
            )
            recognition_expected_channels = self.recognition_conv_layers
            decoder_expected_channels = self.decoder_conv_layers + 1

        channel_schedules = (
            (
                "recognition_conv_channels",
                self.recognition_conv_channels,
                recognition_expected_channels,
                recognition_default_channels,
            ),
            (
                "decoder_conv_channels",
                self.decoder_conv_channels,
                decoder_expected_channels,
                decoder_default_channels,
            ),
        )
        for name, value, expected_length, default in channel_schedules:
            schedule = default if value is None else value
            if not isinstance(schedule, (tuple, list)):
                raise TypeError(f"{name} must be a sequence of positive integers.")
            schedule = tuple(schedule)
            if len(schedule) != expected_length:
                raise ValueError(
                    f"{name} must contain exactly {expected_length} channel widths "
                    "for the selected convolutional architecture."
                )
            if any(
                isinstance(width, bool)
                or not isinstance(width, int)
                or width <= 0
                for width in schedule
            ):
                raise ValueError(f"{name} must contain only positive integers.")
            object.__setattr__(self, name, schedule)

        if self.codebook_structure == "spatial":
            recognition_bottleneck = self.recognition_conv_channels[-1]
            resolved_latent_dim = (
                recognition_bottleneck
                if self.latent_dim is None
                else self.latent_dim
            )
            if resolved_latent_dim != recognition_bottleneck:
                raise ValueError(
                    "For a spatial codebook, latent_dim must equal the "
                    "recognition bottleneck output channels "
                    f"({recognition_bottleneck}); received {resolved_latent_dim}."
                )
        else:
            resolved_latent_dim = 2 if self.latent_dim is None else self.latent_dim
        object.__setattr__(self, "latent_dim", resolved_latent_dim)

        if self.dataset == "CIFAR10":
            if self.observation_model != "discretized_logistic":
                raise ValueError(
                    "CIFAR10 requires the discretized_logistic observation model."
                )
            if self.observation_dim != 3072:
                raise ValueError(
                    "CIFAR10 requires observation_dim=3072 (3 x 32 x 32 RGB)."
                )
            if self.codebook_structure != "spatial":
                raise ValueError("CIFAR10 requires a spatial codebook.")
            if (
                self.recognition_architecture != "conv"
                or self.decoder_architecture != "conv"
            ):
                raise ValueError(
                    "CIFAR10 requires convolutional recognition and decoder networks."
                )
        else:
            if self.observation_model != "bernoulli":
                raise ValueError(
                    "The discretized_logistic observation model is currently "
                    "reserved for native RGB CIFAR10."
                )
            if self.codebook_structure == "spatial":
                if (
                    self.recognition_architecture != "conv"
                    or self.decoder_architecture != "conv"
                ):
                    raise ValueError(
                        "A spatial codebook requires both convolutional "
                        "recognition and decoder networks."
                    )
                if self.observation_dim != 784:
                    raise ValueError(
                        "The spatial MNIST codebook requires "
                        "28 x 28 grayscale observations (D=784)."
                    )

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
        if (
            isinstance(self.horizontal_flip_probability, bool)
            or not isinstance(self.horizontal_flip_probability, (int, float))
            or not math.isfinite(self.horizontal_flip_probability)
            or not 0.0 <= self.horizontal_flip_probability <= 1.0
        ):
            raise ValueError(
                "horizontal_flip_probability must be finite and in [0, 1]."
            )
        if isinstance(self.random_crop_padding, bool) or not isinstance(
            self.random_crop_padding, int
        ):
            raise TypeError("random_crop_padding must be an integer.")
        if self.random_crop_padding < 0:
            raise ValueError("random_crop_padding must be nonnegative.")

        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between zero and one.")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite.")

        if not self.decoder_hidden_dims or not self.recognition_hidden_dims:
            raise ValueError("Hidden dimensions must not be empty.")

        if (
            not isinstance(self.decoder_architecture, str)
            or self.decoder_architecture not in DECODER_ARCHITECTURES
        ):
            raise ValueError(
                f"Invalid decoder_architecture: {self.decoder_architecture!r}."
            )

        expected_conv_observation_dim = (
            3072 if self.dataset == "CIFAR10" else 784
        )
        if (
            self.decoder_architecture == "conv"
            and self.observation_dim != expected_conv_observation_dim
        ):
            raise ValueError(
                "The convolutional decoder requires "
                f"observation_dim={expected_conv_observation_dim} for "
                f"{self.dataset} images."
            )

        if any(width <= 0 for width in (
            *self.decoder_hidden_dims,
            *self.recognition_hidden_dims,
        )):
            raise ValueError("All hidden dimensions must be positive.")
        if self.recognition_architecture not in ARCHITECTURE_NAMES:
            raise ValueError(
                f"Invalid recognition_architecture: {self.recognition_architecture!r}."
            )
        if (
            self.recognition_architecture == "conv"
            and self.observation_dim != expected_conv_observation_dim
        ):
            raise ValueError(
                "The convolutional recognition architecture requires "
                f"observation_dim={expected_conv_observation_dim} for "
                f"{self.dataset} images."
            )

        for name in (
            "recognition_activation",
            "decoder_activation",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or value not in ACTIVATION_NAMES:
                raise ValueError(f"Invalid {name}: {value!r}.")

        for name in (
            "recognition_weight_init",
            "recognition_head_weight_init",
            "decoder_weight_init",
            "decoder_output_weight_init",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or value not in WEIGHT_INIT_NAMES:
                raise ValueError(f"Invalid {name}: {value!r}.")

        for name in (
            "recognition_bias_init",
            "recognition_head_bias_init",
            "decoder_bias_init",
            "decoder_output_bias_init",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or value not in BIAS_INIT_NAMES:
                raise ValueError(f"Invalid {name}: {value!r}.")

        for name in (
            "recognition_bias_value",
            "recognition_head_bias_value",
            "decoder_bias_value",
            "decoder_output_bias_value",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be finite.")

        for name in (
            "recognition_negative_slope",
            "decoder_negative_slope",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(
                    f"{name} must be finite and nonnegative."
                )

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """Return the channel-first shape associated with the selected dataset."""
        return {
            "MNIST": (1, 28, 28),
            "FashionMNIST": (1, 28, 28),
            "CIFAR10": (3, 32, 32),
        }[self.dataset]


@dataclass(frozen=True, slots=True)
class ExperimentOptions:
    """User-selectable options for an experiment run."""

    epochs: int = 10
    resume: bool = False
    restart: bool = False

    categorical_prior: CategoricalPrior = "learned"
    mutual_information_weight: float | None = None

    warmup_epochs: int = 5
    warmup_reconstruction_weight: float = 1.0
    warmup_conditional_codebook_kl_weight: float = 0.05
    warmup_commitment_mse_weight: float = 0.05
    warmup_shared_latent_kl_weight: float = 0.05
    warmup_mutual_information_weight: float | None = None

    wake_codebook_estimator: WakeCodebookEstimator = "sampled"
    codebook_update: CodebookUpdateMode = "gradient"
    online_moments_decay: float = 0.99
    online_moments_min_effective_mass: float = 1.0
    online_moments_variance_epsilon: float = 1e-4
    sleep_component_sampling: SleepComponentSampling = "standard"
    sleep_diagnostics_decay: float = 0.99
    sleep_diagnostics_min_effective_mass: float = 1.0
    objective_config: ObjectiveConfig = ObjectiveConfig()

    def __post_init__(self) -> None:
        if isinstance(self.epochs, bool) or self.epochs <= 0:
            raise ValueError("epochs must be a positive integer.")
        if self.resume and self.restart:
            raise ValueError("resume and restart are mutually exclusive.")
        if self.categorical_prior not in {"learned", "uniform", "pixelcnn"}:
            raise ValueError("Invalid categorical_prior.")
        if (
            isinstance(self.warmup_epochs, bool)
            or not isinstance(self.warmup_epochs, int)
            or self.warmup_epochs < 0
        ):
            raise ValueError("warmup_epochs must be a nonnegative integer.")
        for name in (
            "warmup_reconstruction_weight",
            "warmup_conditional_codebook_kl_weight",
            "warmup_commitment_mse_weight",
            "warmup_shared_latent_kl_weight",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.wake_codebook_estimator not in {
            "sampled",
            "posterior",
            "analytic",
            "disabled",
        }:
            raise ValueError(
                "wake_codebook_estimator must be "
                "'sampled', 'posterior', 'analytic', or 'disabled'."
            )
        if self.codebook_update not in {"gradient", "online-moments"}:
            raise ValueError("Invalid codebook update mode.")
        if (
            isinstance(self.online_moments_decay, bool)
            or not isinstance(self.online_moments_decay, (int, float))
            or not math.isfinite(self.online_moments_decay)
            or not 0.0 <= self.online_moments_decay < 1.0
        ):
            raise ValueError(
                "online_moments_decay must be finite and in [0, 1)."
            )
        if (
            isinstance(self.online_moments_min_effective_mass, bool)
            or not isinstance(
                self.online_moments_min_effective_mass,
                (int, float),
            )
            or not math.isfinite(self.online_moments_min_effective_mass)
            or self.online_moments_min_effective_mass <= 0.0
        ):
            raise ValueError(
                "online_moments_min_effective_mass must be positive and finite."
            )
        if (
            isinstance(self.online_moments_variance_epsilon, bool)
            or not isinstance(
                self.online_moments_variance_epsilon,
                (int, float),
            )
            or not math.isfinite(self.online_moments_variance_epsilon)
            or self.online_moments_variance_epsilon <= 0.0
        ):
            raise ValueError(
                "online_moments_variance_epsilon must be positive and finite."
            )

        if self.sleep_component_sampling not in {"standard", "stratified"}:
            raise ValueError(
                "sleep_component_sampling must be 'standard' or 'stratified'."
            )
        if (
            isinstance(self.sleep_diagnostics_decay, bool)
            or not isinstance(self.sleep_diagnostics_decay, (int, float))
            or not math.isfinite(self.sleep_diagnostics_decay)
            or not 0.0 <= self.sleep_diagnostics_decay < 1.0
        ):
            raise ValueError(
                "sleep_diagnostics_decay must be finite and in [0, 1)."
            )
        if (
            isinstance(self.sleep_diagnostics_min_effective_mass, bool)
            or not isinstance(self.sleep_diagnostics_min_effective_mass, (int, float))
            or not math.isfinite(self.sleep_diagnostics_min_effective_mass)
            or self.sleep_diagnostics_min_effective_mass <= 0.0
        ):
            raise ValueError(
                "sleep_diagnostics_min_effective_mass must be positive and finite."
            )
        if not isinstance(self.objective_config, ObjectiveConfig):
            raise TypeError(
                "objective_config must be an ObjectiveConfig instance."
            )
        if self.categorical_prior == "pixelcnn":
            if self.sleep_component_sampling != "standard":
                raise ValueError(
                    "The PixelCNN prior currently requires standard Sleep sampling."
                )
            if self.objective_config.recognition.categorical_prior_kl != 0.0:
                raise ValueError(
                    "The categorical-prior KL regularizer is not supported "
                    "for the PixelCNN prior."
                )
            if (
                self.objective_config.generative_regularizers
                .categorical_prior_uniform_kl != 0.0
            ):
                raise ValueError(
                    "The factorized prior-uniform KL regularizer is not "
                    "supported for the PixelCNN prior."
                )
        configured_mi_weight = (
            self.objective_config.recognition.mutual_information_reward
        )
        legacy_mi_weight = self.mutual_information_weight
        if legacy_mi_weight is not None:
            if (
                isinstance(legacy_mi_weight, bool)
                or not isinstance(legacy_mi_weight, (int, float))
                or not math.isfinite(legacy_mi_weight)
                or legacy_mi_weight < 0.0
            ):
                raise ValueError(
                    "mutual_information_weight must be finite "
                    "and nonnegative."
                )
            if (
                configured_mi_weight != 0.0
                and not math.isclose(
                    configured_mi_weight,
                    legacy_mi_weight,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "mutual_information_weight conflicts with "
                    "objective_config.recognition."
                )
            if configured_mi_weight != legacy_mi_weight:
                recognition = replace(
                    self.objective_config.recognition,
                    mutual_information_reward=float(legacy_mi_weight),
                )
                object.__setattr__(
                    self,
                    "objective_config",
                    replace(
                        self.objective_config,
                        recognition=recognition,
                    ),
                )
            resolved_mi_weight = float(legacy_mi_weight)
        else:
            resolved_mi_weight = configured_mi_weight

        warmup_mi_weight = self.warmup_mutual_information_weight
        if warmup_mi_weight is None:
            warmup_mi_weight = resolved_mi_weight
        elif (
            isinstance(warmup_mi_weight, bool)
            or not isinstance(warmup_mi_weight, (int, float))
            or not math.isfinite(warmup_mi_weight)
            or warmup_mi_weight < 0.0
        ):
            raise ValueError(
                "warmup_mutual_information_weight must be finite and nonnegative."
            )
        object.__setattr__(
            self,
            "warmup_mutual_information_weight",
            float(warmup_mi_weight),
        )

        # Preserve the old public MI attribute as a resolved compatibility alias.
        object.__setattr__(
            self,
            "mutual_information_weight",
            resolved_mi_weight,
        )

    @property
    def learnable_prior(self) -> bool:
        return self.categorical_prior == "learned"
