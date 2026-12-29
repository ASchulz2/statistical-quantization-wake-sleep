
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.data import (
    CIFAR10Config,
    CIFAR10DataLoaders,
    MNISTConfig,
    MNISTDataLoaders,
    build_image_augmentation,
    create_cifar10_dataloaders,
    create_mnist_dataloaders,
)
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.initialization import (
    collect_posterior_statistics,
    load_recognition_warmup_checkpoint,
    load_stage2_checkpoint,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.models.image_geometry import (
    spatial_downsampling_stages,
    spatial_pyramid_shapes,
)
from statistical_wake_sleep.reproducibility import seed_everything
from statistical_wake_sleep.training import WakeSleepTrainer


@dataclass(slots=True)
class ExperimentComponents:
    """Fully constructed components required to run an experiment."""

    data: MNISTDataLoaders | CIFAR10DataLoaders
    model: WakeSleepModel
    trainer: WakeSleepTrainer
    experiment_config: dict[str, Any]
    initialization_summary: dict[str, Any]


def _create_data(
    settings: ExperimentSettings,
) -> MNISTDataLoaders | CIFAR10DataLoaders:
    train_augmentation = build_image_augmentation(
        horizontal_flip_probability=settings.horizontal_flip_probability,
        random_crop_padding=settings.random_crop_padding,
    )
    if settings.dataset == "CIFAR10":
        return create_cifar10_dataloaders(
            CIFAR10Config(
                data_dir=settings.data_dir,
                batch_size=settings.batch_size,
                validation_fraction=settings.validation_fraction,
                seed=settings.seed,
                num_workers=settings.num_workers,
                download=settings.download,
            ),
            train_augmentation=train_augmentation,
        )

    return create_mnist_dataloaders(
        MNISTConfig(
            dataset=settings.dataset,
            data_dir=settings.data_dir,
            batch_size=settings.batch_size,
            validation_fraction=settings.validation_fraction,
            seed=settings.seed,
            num_workers=settings.num_workers,
            download=settings.download,
        ),
        train_augmentation=train_augmentation,
    )


def _create_model(
    settings: ExperimentSettings,
    options: ExperimentOptions,
) -> WakeSleepModel:
    return WakeSleepModel(
        num_components=settings.num_components,
        latent_dim=settings.latent_dim,
        observation_dim=settings.observation_dim,
        decoder_hidden_dims=settings.decoder_hidden_dims,
        decoder_architecture=settings.decoder_architecture,
        recognition_hidden_dims=settings.recognition_hidden_dims,
        recognition_architecture=settings.recognition_architecture,
        codebook_structure=settings.codebook_structure,
        categorical_prior=options.categorical_prior,
        prior_hidden_channels=settings.prior_hidden_channels,
        prior_layers=settings.prior_layers,
        recognition_conv_layers=settings.recognition_conv_layers,
        decoder_conv_layers=settings.decoder_conv_layers,
        spatial_grid_size=settings.spatial_grid_size,
        recognition_conv_channels=settings.recognition_conv_channels,
        decoder_conv_channels=settings.decoder_conv_channels,
        recognition_convs_per_scale=settings.recognition_convs_per_scale,
        recognition_conv_kernel_size=settings.recognition_conv_kernel_size,
        recognition_downsampling_mode=settings.recognition_downsampling_mode,
        decoder_convs_per_scale=settings.decoder_convs_per_scale,
        decoder_conv_kernel_size=settings.decoder_conv_kernel_size,
        decoder_upsampling_mode=settings.decoder_upsampling_mode,
        image_shape=settings.image_shape,
        observation_model=settings.observation_model,
        decoder_num_mixtures=settings.decoder_num_mixtures,
        learnable_prior=options.learnable_prior,

        recognition_activation=settings.recognition_activation,
        recognition_weight_init=settings.recognition_weight_init,
        recognition_bias_init=settings.recognition_bias_init,
        recognition_bias_value=settings.recognition_bias_value,
        recognition_negative_slope=settings.recognition_negative_slope,
        recognition_head_weight_init=settings.recognition_head_weight_init,
        recognition_head_bias_init=settings.recognition_head_bias_init,
        recognition_head_bias_value=settings.recognition_head_bias_value,

        decoder_activation=settings.decoder_activation,
        decoder_weight_init=settings.decoder_weight_init,
        decoder_bias_init=settings.decoder_bias_init,
        decoder_bias_value=settings.decoder_bias_value,
        decoder_negative_slope=settings.decoder_negative_slope,
        decoder_output_weight_init=settings.decoder_output_weight_init,
        decoder_output_bias_init=settings.decoder_output_bias_init,
        decoder_output_bias_value=settings.decoder_output_bias_value,
    )


def _initialize_model(
    model: WakeSleepModel,
    data: MNISTDataLoaders | CIFAR10DataLoaders,
    options: ExperimentOptions,
    settings: ExperimentSettings,
) -> dict[str, Any]:
    """Apply the selected initialization and return diagnostic metadata."""
    mode = options.initialization

    if mode == "random":
        return {"method": "random"}

    if mode == "stage1":
        model.initialize_stage1(data.pixel_means)

        return {
            "method": "stage1",
            "pixel_mean_min": float(data.pixel_means.min().item()),
            "pixel_mean_max": float(data.pixel_means.max().item()),
            "mean_decoder_output_bias": float(
                model.generative.decoder.output_bias.mean().item()
            ),
        }

    if mode == "pixel-bias":
        model.initialize_pixel_bias(data.pixel_means)

        return {
            "method": "pixel-bias",
            "pixel_mean_min": float(data.pixel_means.min().item()),
            "pixel_mean_max": float(data.pixel_means.max().item()),
            "mean_decoder_output_bias": float(
                model.generative.decoder.output_bias.mean().item()
            ),
        }

    if mode == "recognition-only":
        model.initialize_recognition_only()

        return {
            "method": "recognition-only",
            "recognition_weight_std": 1e-2,
        }

    initialization_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model.to(initialization_device)

    if mode == "posterior-codebook":
        warmup_info = load_recognition_warmup_checkpoint(
            model,
            options.codebook_warmup_checkpoint,
            dataset=settings.dataset,
            seed=settings.seed,
        )

        statistics = collect_posterior_statistics(
            model,
            data.codebook_initialization,
        )

        masses = model.initialize_codebook_from_posterior(
            statistics.responsibilities,
            statistics.means,
            statistics.variances,
            shrinkage_strength=options.codebook_shrinkage_strength,
            variance_epsilon=1e-4,
        )

        probabilities = statistics.responsibilities.reshape(
            -1, settings.num_components
        ).mean(dim=0)
        hard_counts = torch.bincount(
            statistics.responsibilities.argmax(dim=-1).reshape(-1),
            minlength=settings.num_components,
        )

        tiny = torch.finfo(probabilities.dtype).tiny
        entropy = -(
            probabilities * probabilities.clamp_min(tiny).log()
        ).sum()

        shrinkage = (
            options.codebook_shrinkage_strength
            / (masses + options.codebook_shrinkage_strength)
        )

        codebook_variances = model.generative.codebook.variances.detach()

        return {
            "method": "recognition_posterior_moment_matching",
            "warmup_checkpoint": str(options.codebook_warmup_checkpoint),
            "warmup_best_mi_epoch": warmup_info[
                "best_mutual_information_epoch"
            ],
            "warmup_best_validation_mi": warmup_info[
                "best_validation_mutual_information"
            ],
            "posterior_observations": statistics.num_samples,
            "aggregate_posterior_perplexity": float(entropy.exp().item()),
            "hard_components_used": int((hard_counts > 0).sum().item()),
            "shrinkage_strength": options.codebook_shrinkage_strength,
            "components_shrinkage_at_least_half": int(
                (shrinkage >= 0.5).sum().item()
            ),
            "initialized_variance_min": float(
                codebook_variances.min().item()
            ),
            "initialized_variance_mean": float(
                codebook_variances.mean().item()
            ),
            "initialized_variance_max": float(
                codebook_variances.max().item()
            ),
        }

    if mode == "stage2-checkpoint":
        stage2_info = load_stage2_checkpoint(
            model,
            options.stage2_checkpoint,
            dataset=settings.dataset,
            seed=settings.seed,
        )

        return {
            "method": "stage2_best_mutual_information_checkpoint",
            **stage2_info,
            "optimizer_states": "fresh",
        }

    raise ValueError(f"Unsupported initialization mode: {mode}")


def _build_experiment_config(
    settings: ExperimentSettings,
    options: ExperimentOptions,
    trainer: WakeSleepTrainer,
    data: MNISTDataLoaders | CIFAR10DataLoaders,
) -> dict[str, Any]:
    """Build the established checkpoint-compatible experiment metadata."""
    config: dict[str, Any] = {
        "dataset": settings.dataset,
        "seed": settings.seed,
        "batch_size": settings.batch_size,
        "validation_fraction": settings.validation_fraction,
        "num_workers": settings.num_workers,
        "horizontal_flip_probability": settings.horizontal_flip_probability,
        "random_crop_padding": settings.random_crop_padding,
        "num_components": settings.num_components,
        "codebook_structure": settings.codebook_structure,
        "num_latent_positions": trainer.model.num_latent_positions,
        "spatial_grid_size": settings.spatial_grid_size,
        "spatial_downsampling_stages": (
            spatial_downsampling_stages(
                settings.image_shape,
                (settings.spatial_grid_size, settings.spatial_grid_size),
            )
            if settings.codebook_structure == "spatial"
            else None
        ),
        "spatial_pyramid_shapes": (
            [
                list(shape)
                for shape in spatial_pyramid_shapes(
                    settings.image_shape,
                    (settings.spatial_grid_size, settings.spatial_grid_size),
                )
            ]
            if settings.codebook_structure == "spatial"
            else None
        ),
        "convolutional_block_type": (
            "plain_non_residual_multiscale"
            if settings.codebook_structure == "spatial"
            else "legacy"
        ),
        "spatial_grid_shape": (
            list(trainer.model.spatial_grid_shape)
            if trainer.model.spatial_grid_shape is not None
            else None
        ),
        "latent_dim": settings.latent_dim,
        "observation_dim": settings.observation_dim,
        "learning_rate": settings.learning_rate,
        "decoder_hidden_dims": list(settings.decoder_hidden_dims),
        "decoder_conv_layers": settings.decoder_conv_layers,
        "decoder_conv_channels": list(settings.decoder_conv_channels),
        "decoder_convs_per_scale": settings.decoder_convs_per_scale,
        "decoder_conv_kernel_size": settings.decoder_conv_kernel_size,
        "decoder_upsampling_mode": settings.decoder_upsampling_mode,
        "decoder_architecture": settings.decoder_architecture,
        "recognition_hidden_dims": list(settings.recognition_hidden_dims),
        "recognition_conv_layers": settings.recognition_conv_layers,
        "recognition_conv_channels": list(settings.recognition_conv_channels),
        "recognition_convs_per_scale": settings.recognition_convs_per_scale,
        "recognition_conv_kernel_size": settings.recognition_conv_kernel_size,
        "recognition_downsampling_mode": settings.recognition_downsampling_mode,
        "recognition_architecture": settings.recognition_architecture,
        "recognition_activation": settings.recognition_activation,
        "recognition_weight_init": settings.recognition_weight_init,
        "recognition_bias_init": settings.recognition_bias_init,
        "recognition_bias_value": settings.recognition_bias_value,
        "recognition_negative_slope": settings.recognition_negative_slope,
        "recognition_head_weight_init": (
            settings.recognition_head_weight_init
        ),
        "recognition_head_bias_init": settings.recognition_head_bias_init,
        "recognition_head_bias_value": (
            settings.recognition_head_bias_value
        ),
        "decoder_activation": settings.decoder_activation,
        "decoder_weight_init": settings.decoder_weight_init,
        "decoder_bias_init": settings.decoder_bias_init,
        "decoder_bias_value": settings.decoder_bias_value,
        "decoder_negative_slope": settings.decoder_negative_slope,
        "decoder_output_weight_init": settings.decoder_output_weight_init,
        "decoder_output_bias_init": settings.decoder_output_bias_init,
        "decoder_output_bias_value": settings.decoder_output_bias_value,
        "num_posterior_samples": settings.num_posterior_samples,
        "device": str(trainer.device),
        "categorical_prior": options.categorical_prior,
        "prior_hidden_channels": settings.prior_hidden_channels,
        "prior_layers": settings.prior_layers,
        "mutual_information_weight": options.mutual_information_weight,
        "initialization": options.initialization,
        "wake_codebook_estimator": options.wake_codebook_estimator,
        "codebook_update": options.codebook_update,
        "online_moments_decay": options.online_moments_decay,
        "online_moments_min_effective_mass": (
            options.online_moments_min_effective_mass
        ),
        "online_moments_variance_epsilon": (
            options.online_moments_variance_epsilon
        ),
        "sleep_component_sampling": options.sleep_component_sampling,
        "sleep_diagnostics_decay": options.sleep_diagnostics_decay,
        "sleep_diagnostics_min_effective_mass": (
            options.sleep_diagnostics_min_effective_mass
        ),
        "sleep_diagnostics_reference_batch_size": (
            settings.batch_size * trainer.model.num_latent_positions
        ),
        "objective_config": asdict(options.objective_config),
    }

    if options.initialization == "posterior-codebook":
        config["codebook_initialization"] = {
            "method": "recognition_posterior_moment_matching",
            "warmup_checkpoint": str(options.codebook_warmup_checkpoint),
            "shrinkage_strength": options.codebook_shrinkage_strength,
            "variance_epsilon": 1e-4,
            "posterior_data_split": "training",
            "posterior_binarization": (
                "not_applied" if settings.dataset == "CIFAR10" else "fixed"
            ),
            "posterior_input_transform": (
                "rgb_uint8_to_signed_float"
                if settings.dataset == "CIFAR10"
                else "fixed_binarization"
            ),
            "posterior_samples": len(data.codebook_initialization.dataset),
        }

    if options.initialization == "stage2-checkpoint":
        config["stage2_checkpoint"] = str(options.stage2_checkpoint)

    if settings.dataset == "CIFAR10":
        config.update(
            {
                "image_shape": list(settings.image_shape),
                "observation_model": settings.observation_model,
                "decoder_num_mixtures": settings.decoder_num_mixtures,
                "channel_order": "RGB",
                "input_range": [-1.0, 1.0],
                "input_quantization_levels": 256,
                "pixel_mean_initialization_range": [0.0, 1.0],
            }
        )

    return config


def create_experiment_components(
    options: ExperimentOptions,
    settings: ExperimentSettings | None = None,
) -> ExperimentComponents:
    """Create reproducible data, model, initialization, and trainer."""
    settings = settings or ExperimentSettings()
    if (
        options.categorical_prior == "pixelcnn"
        and settings.codebook_structure != "spatial"
    ):
        raise ValueError(
            "The PixelCNN categorical prior requires spatial codebook structure."
        )

    seed_everything(settings.seed)

    data = _create_data(settings)
    model = _create_model(settings, options)

    if options.resume:
        initialization_summary = {
            "method": options.initialization,
            "restored_from": "latest.pt",
        }
    else:
        initialization_summary = _initialize_model(
            model,
            data,
            options,
            settings,
        )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            epochs=options.epochs,
            learning_rate=settings.learning_rate,
            objective_config=options.objective_config,
            wake_codebook_estimator=options.wake_codebook_estimator,
            codebook_update=options.codebook_update,
            online_moments_decay=options.online_moments_decay,
            online_moments_min_effective_mass=(
                options.online_moments_min_effective_mass
            ),
            online_moments_variance_epsilon=(
                options.online_moments_variance_epsilon
            ),
            online_moments_reference_batch_size=(
                settings.batch_size * model.num_latent_positions
            ),
            sleep_component_sampling=options.sleep_component_sampling,
            sleep_diagnostics_decay=options.sleep_diagnostics_decay,
            sleep_diagnostics_min_effective_mass=(
                options.sleep_diagnostics_min_effective_mass
            ),
            sleep_diagnostics_reference_batch_size=(
                settings.batch_size * model.num_latent_positions
            ),
            seed=settings.seed,
            device="auto",
        ),
    )

    experiment_config = _build_experiment_config(
        settings,
        options,
        trainer,
        data,
    )

    return ExperimentComponents(
        data=data,
        model=model,
        trainer=trainer,
        experiment_config=experiment_config,
        initialization_summary=initialization_summary,
    )
