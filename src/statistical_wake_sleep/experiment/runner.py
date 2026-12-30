
"""Run and manage a complete statistical Wake-Sleep experiment."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from math import isqrt
from pathlib import Path
from typing import Any

from statistical_wake_sleep.checkpointing import (
    load_checkpoint,
    save_checkpoint,
)
from statistical_wake_sleep.evaluation import (
    ValidationMetrics,
    evaluate_model,
)
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.factory import (
    ExperimentComponents,
    create_experiment_components,
)
from statistical_wake_sleep.experiment.paths import ExperimentPaths
from statistical_wake_sleep.experiment.reporting import (
    check_finite_values,
    print_component_diagnostics,
    print_epoch_metrics,
    print_model_specifications,
    print_objective_configuration,
    print_runtime_summary,
    save_history_json,
)
from statistical_wake_sleep.experiment.state import ExperimentState
from statistical_wake_sleep.objectives import ObjectiveConfig
from statistical_wake_sleep.reproducibility import seed_everything
from statistical_wake_sleep.training.warmup import ReconstructionWarmup


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    """Result and runtime context of a completed experiment."""

    components: ExperimentComponents
    state: ExperimentState
    paths: ExperimentPaths


def _prepare_checkpoint_directory(
    options: ExperimentOptions,
    paths: ExperimentPaths,
) -> None:
    """Validate the experiment directory and apply restart semantics."""
    if options.resume and not paths.latest.is_file():
        if not (
            options.warmup_epochs > 0
            and paths.warmup_latest.is_file()
        ):
            raise FileNotFoundError(
                "Cannot resume: neither the Wake-Sleep checkpoint nor an "
                f"active warm-up checkpoint exists at {paths.latest} or "
                f"{paths.warmup_latest}."
            )

    if options.restart:
        for path in paths.checkpoint_files:
            if path.exists():
                path.unlink()
        return

    if not options.resume:
        existing_files = [
            path for path in paths.checkpoint_files if path.exists()
        ]

        if existing_files:
            raise FileExistsError(
                "An experiment already exists. Use --resume to continue "
                "or --restart to begin a new experiment."
            )



def _set_spatial_geometry_defaults(config: dict[str, Any]) -> None:
    """Infer default grid metadata for checkpoints predating explicit grids."""
    config.setdefault("spatial_grid_size", None)
    config.setdefault("spatial_grid_shape", None)

    if config.get("codebook_structure", "global") != "spatial":
        return

    grid_size = config["spatial_grid_size"]
    if grid_size is None:
        image_shape = config.get("image_shape")
        if isinstance(image_shape, (list, tuple)) and len(image_shape) == 3:
            grid_size = int(image_shape[1]) // 4
        else:
            num_positions = int(config.get("num_latent_positions", 1))
            inferred_size = isqrt(num_positions)
            if inferred_size * inferred_size == num_positions:
                grid_size = inferred_size
            else:
                grid_size = 8 if config.get("dataset") == "CIFAR10" else 7
        config["spatial_grid_size"] = grid_size

    if config["spatial_grid_shape"] is None:
        config["spatial_grid_shape"] = [grid_size, grid_size]


def _validate_resume_configuration(
    saved_extra_state: dict[str, Any],
    current_experiment_config: dict[str, Any],
) -> None:
    """Reject resumes whose scientific configuration has changed."""
    saved_config = dict(saved_extra_state.get("experiment_config", {}))

    # Defaults for fields introduced after older checkpoints were created.
    saved_config.setdefault("codebook_structure", "global")
    saved_config.setdefault("num_latent_positions", 1)
    saved_config.setdefault("prior_hidden_channels", 32)
    saved_config.setdefault("prior_layers", 5)
    saved_recognition_layers = saved_config.get("recognition_conv_layers", 2)
    saved_recognition_channels = (
        [32, 64] + [64] * (saved_recognition_layers - 2)
        if saved_recognition_layers >= 2
        else [32] * saved_recognition_layers
    )
    saved_config.setdefault("recognition_conv_channels", saved_recognition_channels)
    saved_decoder_layers = saved_config.get("decoder_conv_layers", 1)
    saved_config.setdefault("decoder_conv_channels", [64] + [32] * saved_decoder_layers)
    saved_config.setdefault("horizontal_flip_probability", 0.0)
    saved_config.setdefault("random_crop_padding", 0)
    saved_config.setdefault("recognition_convs_per_scale", 1)
    saved_config.setdefault("recognition_conv_kernel_size", 3)
    saved_config.setdefault("recognition_downsampling_mode", "strided_conv")
    saved_config.setdefault("decoder_convs_per_scale", 1)
    saved_config.setdefault("decoder_conv_kernel_size", 3)
    saved_config.setdefault("decoder_upsampling_mode", "nearest")
    saved_config.setdefault("spatial_downsampling_stages", None)
    saved_config.setdefault("spatial_pyramid_shapes", None)
    saved_config.setdefault(
        "convolutional_block_type",
        "legacy",
    )
    saved_config.setdefault("shared_latent", False)
    saved_config.setdefault("pixelcnn_condition_on_shared_latents", True)
    saved_config.setdefault("shared_conditioning_layers", 4)
    saved_config.setdefault("wake_codebook_estimator", "sampled")
    saved_config.setdefault("codebook_update", "gradient")
    saved_config.setdefault("online_moments_decay", 0.99)
    saved_config.setdefault("online_moments_min_effective_mass", 1.0)
    saved_config.setdefault("online_moments_variance_epsilon", 1e-4)
    saved_config.setdefault("mutual_information_weight", 0.0)
    for obsolete_key in (
        "initialization",
        "codebook_initialization",
        "stage2_checkpoint",
    ):
        saved_config.pop(obsolete_key, None)
    _set_spatial_geometry_defaults(saved_config)

    # Older checkpoints stored the MI weight separately and had no
    # modular objective configuration.
    legacy_objective_config = asdict(ObjectiveConfig())
    legacy_objective_config["recognition"][
        "mutual_information_reward"
    ] = saved_config["mutual_information_weight"]

    saved_config.setdefault(
        "objective_config",
        legacy_objective_config,
    )
    # New Sleep moment-matching weights default to the legacy objective when
    # loading checkpoints written before this objective was introduced.
    saved_objectives = saved_config.get("objective_config")
    if isinstance(saved_objectives, dict):
        saved_sleep_weights = saved_objectives.setdefault("sleep", {})
        if isinstance(saved_sleep_weights, dict):
            saved_sleep_weights.setdefault("moment_matching", 0.0)
            saved_sleep_weights.setdefault(
                "moment_matching_variance_weight",
                1.0,
            )
        saved_recognition_weights = saved_objectives.setdefault(
            "recognition",
            {},
        )
        if isinstance(saved_recognition_weights, dict):
            saved_recognition_weights.setdefault("shared_latent_kl", 0.0)

    # Lightweight test factories and older callers may omit fields that were
    # introduced with the spatial codebook. Interpret them as the legacy
    # single-position global structure on both sides of the comparison.
    current_config = dict(current_experiment_config)
    current_config.setdefault("codebook_structure", "global")
    current_config.setdefault("num_latent_positions", 1)
    current_config.setdefault("prior_hidden_channels", 32)
    current_config.setdefault("prior_layers", 5)
    current_recognition_layers = current_config.get("recognition_conv_layers", 2)
    current_recognition_channels = (
        [32, 64] + [64] * (current_recognition_layers - 2)
        if current_recognition_layers >= 2
        else [32] * current_recognition_layers
    )
    current_config.setdefault("recognition_conv_channels", current_recognition_channels)
    current_decoder_layers = current_config.get("decoder_conv_layers", 1)
    current_config.setdefault("decoder_conv_channels", [64] + [32] * current_decoder_layers)

    # Defaults for configurations created before image augmentation.
    current_config.setdefault("horizontal_flip_probability", 0.0)
    current_config.setdefault("random_crop_padding", 0)
    current_config.setdefault("recognition_convs_per_scale", 1)
    current_config.setdefault("recognition_conv_kernel_size", 3)
    current_config.setdefault("recognition_downsampling_mode", "strided_conv")
    current_config.setdefault("decoder_convs_per_scale", 1)
    current_config.setdefault("decoder_conv_kernel_size", 3)
    current_config.setdefault("decoder_upsampling_mode", "nearest")
    current_config.setdefault("spatial_downsampling_stages", None)
    current_config.setdefault("spatial_pyramid_shapes", None)
    current_config.setdefault("convolutional_block_type", "legacy")
    current_config.setdefault("shared_latent", False)
    current_config.setdefault("pixelcnn_condition_on_shared_latents", True)
    current_config.setdefault("shared_conditioning_layers", 4)

    _set_spatial_geometry_defaults(current_config)

    saved_warmup = saved_config.get("warmup")
    if isinstance(saved_warmup, dict):
        saved_warmup.setdefault("shared_latent_kl_weight", 0.05)

    if "warmup" not in saved_config and "warmup" in current_config:
        if current_config["warmup"].get("epochs") == 0:
            saved_config["warmup"] = current_config["warmup"]
        else:
            raise ValueError(
                "This checkpoint predates integrated reconstruction warm-up. "
                "Resume it only with --warmup-epochs 0, or start a new run."
            )

    if saved_config != current_config:
        missing = object()
        differing_fields = {
            key: {
                "saved": saved_config.get(key, missing),
                "current": current_config.get(key, missing),
            }
            for key in saved_config.keys() | current_config.keys()
            if saved_config.get(key, missing)
            != current_config.get(key, missing)
        }

        raise ValueError(
            "The current experiment configuration differs from the "
            f"checkpoint. Differing fields: {differing_fields}"
        )


def _restore_experiment_state(
    saved_extra_state: dict[str, Any],
    completed_epochs: int,
) -> ExperimentState:
    """Restore validation history and best-checkpoint tracking."""
    return ExperimentState.from_checkpoint(
        saved_extra_state,
        completed_epochs,
    )


def _checkpoint_extra_state(
    components: ExperimentComponents,
    state: ExperimentState,
) -> dict[str, Any]:
    """Build the established checkpoint metadata structure."""
    return state.to_checkpoint_extra_state(
        components.experiment_config,
    )


def _save_resumable_checkpoint(
    path: Path,
    components: ExperimentComponents,
    state: ExperimentState,
) -> None:
    """Save model, optimizers, RNG states, and experiment metadata."""
    save_checkpoint(
        path,
        components.trainer,
        train_loader=components.data.train,
        extra_state=_checkpoint_extra_state(components, state),
    )


def _recover_best_checkpoints(
    components: ExperimentComponents,
    state: ExperimentState,
    paths: ExperimentPaths,
) -> None:
    """Recover best checkpoints after an interrupted checkpoint update."""
    if state.start_epoch <= 0:
        return

    # latest.pt is written before the criterion-specific best checkpoints.
    # A process interruption between those writes must not lose a best
    # checkpoint when the latest epoch also wins that criterion.
    if state.best_epoch == state.start_epoch:
        _save_resumable_checkpoint(
            paths.best_wake,
            components,
            state,
        )

    # Rewrite a criterion-specific checkpoint whenever the latest epoch
    # won that criterion. The existing file may be an older best checkpoint
    # whose replacement was interrupted.
    if state.best_mutual_information_epoch == state.start_epoch:
        _save_resumable_checkpoint(
            paths.best_mutual_information,
            components,
            state,
        )

    if state.best_soft_commitment_epoch == state.start_epoch:
        _save_resumable_checkpoint(
            paths.best_soft_commitment,
            components,
            state,
        )

    if state.best_reconstruction_nll_epoch == state.start_epoch:
        _save_resumable_checkpoint(
            paths.best_reconstruction_nll,
            components,
            state,
        )


def _save_history(
    components: ExperimentComponents,
    state: ExperimentState,
    paths: ExperimentPaths,
) -> None:
    """Persist the complete training and validation history."""
    save_history_json(
        path=paths.history,
        experiment_config=components.experiment_config,
        trainer=components.trainer,
        validation_history=state.validation_history,
        best_validation_wake_loss=state.best_validation_wake_loss,
        best_epoch=state.best_epoch,
        best_validation_mutual_information=(
            state.best_validation_mutual_information
        ),
        best_mutual_information_epoch=(
            state.best_mutual_information_epoch
        ),
        best_validation_soft_commitment_mse_per_dimension=(
            state.best_validation_soft_commitment_mse_per_dimension
        ),
        best_soft_commitment_epoch=state.best_soft_commitment_epoch,
        best_validation_reconstruction_nll=(
            state.best_validation_reconstruction_nll
        ),
        best_reconstruction_nll_epoch=(
            state.best_reconstruction_nll_epoch
        ),
        epoch_runtime_seconds=state.epoch_runtime_seconds,
    )


def _print_experiment_configuration(
    components: ExperimentComponents,
    settings: ExperimentSettings,
    options: ExperimentOptions,
    paths: ExperimentPaths,
    completed_epochs: int,
) -> None:
    """Print the active experiment configuration."""
    data = components.data
    trainer = components.trainer

    print("\nDevice:", trainer.device)

    if trainer.device.type == "cuda":
        import torch

        print("GPU:", torch.cuda.get_device_name(trainer.device))

    print("\nExperiment configuration")
    print("  Dataset:            ", settings.dataset)
    print("  Training samples:   ", len(data.train.dataset))
    print("  Validation samples: ", len(data.validation.dataset))
    print("  Test samples:       ", len(data.test.dataset))
    print("  Batch size:         ", settings.batch_size)
    print("  Batches per epoch:  ", len(data.train))
    print("  Target epochs:      ", options.epochs)
    print("  Completed epochs:   ", completed_epochs)
    print("  Components:         ", settings.num_components)
    print("  Codebook structure: ", settings.codebook_structure)
    print("  Latent positions:   ", components.model.num_latent_positions)
    if settings.dataset == "CIFAR10":
        print("  Image shape:        ", settings.image_shape)
        print("  Observation model:  ", settings.observation_model)
        print("  Logistic mixtures:  ", settings.decoder_num_mixtures)
        print("  Input range:        ", "[-1, 1] (256 quantization levels)")
    print("  Latent dimension:   ", settings.latent_dim)
    print("  Shared latent:      ", settings.shared_latent)
    if settings.shared_latent:
        print(
            "  PixelCNN conditioning:",
            settings.pixelcnn_condition_on_shared_latents,
        )
        print(
            "  Shared conditioning layers:",
            settings.shared_conditioning_layers,
        )
    print("  Learning rate:      ", settings.learning_rate)
    print("  Random seed:        ", settings.seed)
    print("  Mutual information weight:", options.mutual_information_weight)
    print("  Categorical prior:  ", options.categorical_prior)
    if options.categorical_prior == "pixelcnn":
        print("  PixelCNN channels:  ", settings.prior_hidden_channels)
        print("  PixelCNN B layers:  ", settings.prior_layers)
        print("  Raster order:        row-major")
    print("  Reconstruction warm-up epochs:", options.warmup_epochs)
    if options.warmup_epochs > 0:
        print(
            "  Warm-up objective weights:",
            {
                "reconstruction": options.warmup_reconstruction_weight,
                "conditional_codebook_kl": (
                    options.warmup_conditional_codebook_kl_weight
                ),
                "commitment_mse": options.warmup_commitment_mse_weight,
                "shared_latent_kl": options.warmup_shared_latent_kl_weight,
                "mutual_information": (
                    options.warmup_mutual_information_weight
                ),
            },
        )
    print("  Wake codebook estimator:", options.wake_codebook_estimator)
    print("  Codebook update:    ", options.codebook_update)
    if options.codebook_update == "online-moments":
        print("  Online moment decay:", options.online_moments_decay)
        print(
            "  Minimum effective mass:",
            options.online_moments_min_effective_mass,
        )
        print("  Variance epsilon:  ", options.online_moments_variance_epsilon)
    print("  Checkpoint folder:  ", paths.checkpoint_dir)
    print_model_specifications(components.model, settings)
    print_objective_configuration(options.objective_config)


def _synchronize_device(device: Any) -> None:
    """Wait for queued CUDA work before measuring wall-clock runtime."""
    if getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(device)


def run_experiment(
    options: ExperimentOptions,
    settings: ExperimentSettings | None = None,
    *,
    checkpoint_root: Path = Path("checkpoints"),
) -> ExperimentRun:
    """Execute training, validation, checkpointing, and history reporting.

    The requested epoch count is a total target, not an additional number
    of epochs when resuming.
    """
    settings = settings or ExperimentSettings()

    paths = ExperimentPaths.create(
        options=options,
        settings=settings,
        root=checkpoint_root,
    )

    _prepare_checkpoint_directory(options, paths)

    # Reproducibility must be established before creating the data loaders
    # and model. Resume restores the saved RNG states after construction.
    seed_everything(settings.seed)

    components = create_experiment_components(
        options=options,
        settings=settings,
    )

    state = ExperimentState()
    has_main_checkpoint = options.resume and paths.latest.is_file()

    if not has_main_checkpoint and options.warmup_epochs > 0:
        if settings.num_workers != 0:
            raise ValueError(
                "Resumable reconstruction warm-up currently requires "
                "num_workers=0."
            )

        warmup = ReconstructionWarmup(
            components.model,
            learning_rate=settings.learning_rate,
            reconstruction_weight=options.warmup_reconstruction_weight,
            conditional_codebook_kl_weight=(
                options.warmup_conditional_codebook_kl_weight
            ),
            commitment_mse_weight=options.warmup_commitment_mse_weight,
            shared_latent_kl_weight=(
                options.warmup_shared_latent_kl_weight
            ),
            mutual_information_weight=(
                options.warmup_mutual_information_weight
            ),
            device=components.trainer.device,
        )

        if options.resume:
            print(f"\nLoading warm-up checkpoint: {paths.warmup_latest}")
            warmup.load_checkpoint(
                paths.warmup_latest,
                train_loader=components.data.train,
                experiment_config=components.experiment_config,
            )
            print(
                "Resuming reconstruction warm-up after epoch "
                f"{warmup.completed_epochs}."
            )
        else:
            warmup.save_checkpoint(
                paths.warmup_latest,
                train_loader=components.data.train,
                experiment_config=components.experiment_config,
            )
            warmup.save_history(
                paths.warmup_history,
                experiment_config=components.experiment_config,
            )

        while warmup.completed_epochs < options.warmup_epochs:
            warmup_metrics = warmup.train_epoch(components.data.train)
            print(
                f"\nWarm-up epoch {warmup_metrics.epoch}/"
                f"{options.warmup_epochs}"
            )
            print(
                "  Reconstruction NLL:       "
                f"{warmup_metrics.reconstruction_nll:.6f}"
            )
            print(
                "  Conditional codebook KL:   "
                f"{warmup_metrics.conditional_codebook_kl:.6f}"
            )
            print(
                "  Soft commitment MSE:      "
                f"{warmup_metrics.commitment_mse:.6f}"
            )
            print(
                "  Sum position-wise MI:      "
                f"{warmup_metrics.mutual_information:.6f} nats"
            )
            print(
                "  Shared latent KL:           "
                f"{warmup_metrics.shared_latent_kl:.6f} nats"
            )
            print(
                "  Total warm-up objective:   "
                f"{warmup_metrics.total_objective:.6f}"
            )
            warmup.save_checkpoint(
                paths.warmup_latest,
                train_loader=components.data.train,
                experiment_config=components.experiment_config,
            )
            warmup.save_history(
                paths.warmup_history,
                experiment_config=components.experiment_config,
            )
            print(f"  Warm-up checkpoint saved: {paths.warmup_latest}")

        warmup.save_history(
            paths.warmup_history,
            experiment_config=components.experiment_config,
        )
        components.warmup_summary["reconstruction"] = {
            "completed_epochs": warmup.completed_epochs,
            "checkpoint": str(paths.warmup_latest),
            "history": str(paths.warmup_history),
        }
        print("\nReconstruction warm-up completed.")

    if has_main_checkpoint:
        print(f"\nLoading checkpoint: {paths.latest}")

        checkpoint_info = load_checkpoint(
            paths.latest,
            components.trainer,
            train_loader=components.data.train,
        )

        saved_extra_state = checkpoint_info["extra_state"]

        _validate_resume_configuration(
            saved_extra_state,
            components.experiment_config,
        )

        state = _restore_experiment_state(
            saved_extra_state,
            checkpoint_info["epoch"],
        )

        print(f"Resumed after epoch {state.start_epoch}.")

        _recover_best_checkpoints(
            components,
            state,
            paths,
        )

    if state.start_epoch > options.epochs:
        raise ValueError(
            f"Checkpoint already contains {state.start_epoch} epochs, "
            f"which exceeds the requested target of {options.epochs}."
        )

    _print_experiment_configuration(
        components,
        settings,
        options,
        paths,
        state.start_epoch,
    )

    if state.start_epoch == options.epochs:
        print("\nRequested training target has already been reached.")

    # Train and validate one epoch at a time. This ensures that every
    # completed epoch has a corresponding resumable checkpoint.
    for _ in range(state.start_epoch, options.epochs):
        _synchronize_device(components.trainer.device)
        epoch_start_time = time.perf_counter()

        training_metrics = components.trainer.fit(
            components.data.train,
            epochs=1,
        )[0]

        validation_metrics = evaluate_model(
            components.model,
            components.data.validation,
            device=components.trainer.device,
            seed=settings.seed + 1,
            num_posterior_samples=settings.num_posterior_samples,
            wake_codebook_estimator=options.wake_codebook_estimator,
        )

        check_finite_values(
            components.model,
            training_metrics,
            validation_metrics,
        )
        _synchronize_device(components.trainer.device)
        epoch_runtime_seconds = time.perf_counter() - epoch_start_time

        print_epoch_metrics(
            training_metrics,
            validation_metrics,
            categorical_prior=options.categorical_prior,
            codebook_structure=settings.codebook_structure,
            epoch_runtime_seconds=epoch_runtime_seconds,
            num_pixels=settings.image_shape[-2] * settings.image_shape[-1],
            objective_config=options.objective_config,
        )

        (
            is_best_wake,
            is_best_mutual_information,
            is_best_soft_commitment,
            is_best_reconstruction_nll,
        ) = state.record_validation(
            validation_metrics,
            training_metrics.epoch,
            runtime_seconds=epoch_runtime_seconds,
        )
        state.start_epoch = training_metrics.epoch

        # Save latest first. If interrupted afterward, resume can recover
        # any criterion-specific best checkpoint updated in this epoch.
        _save_resumable_checkpoint(
            paths.latest,
            components,
            state,
        )

        if is_best_wake:
            _save_resumable_checkpoint(
                paths.best_wake,
                components,
                state,
            )
            print(
                f"\nNew best checkpoint: epoch {state.best_epoch}, "
                "validation Wake loss "
                f"{state.best_validation_wake_loss:.6f}"
            )

        if is_best_mutual_information:
            _save_resumable_checkpoint(
                paths.best_mutual_information,
                components,
                state,
            )
            print(
                "\nNew best mutual-information checkpoint: "
                f"epoch {state.best_mutual_information_epoch}, "
                "validation MI "
                f"{state.best_validation_mutual_information:.6f} nats"
            )

        if is_best_soft_commitment:
            _save_resumable_checkpoint(
                paths.best_soft_commitment,
                components,
                state,
            )
            print(
                "\nNew best soft-commitment checkpoint: "
                f"epoch {state.best_soft_commitment_epoch}, "
                "validation soft commitment "
                f"{state.best_validation_soft_commitment_mse_per_dimension:.6f}"
            )

        if is_best_reconstruction_nll:
            _save_resumable_checkpoint(
                paths.best_reconstruction_nll,
                components,
                state,
            )
            print(
                "\nNew best reconstruction-NLL checkpoint: "
                f"epoch {state.best_reconstruction_nll_epoch}, "
                "validation reconstruction NLL "
                f"{state.best_validation_reconstruction_nll:.6f}"
            )

        _save_history(
            components,
            state,
            paths,
        )

        print(f"\nLatest checkpoint saved: {paths.latest}")

    if not state.validation_history:
        raise RuntimeError("No validation history is available.")

    # Rewrite history even when no training was needed. This also upgrades
    # older validation records to the current metrics schema.
    _save_history(
        components,
        state,
        paths,
    )

    final_validation = ValidationMetrics(
        **state.validation_history[-1]
    )

    print_component_diagnostics(
        final_validation,
        categorical_prior=options.categorical_prior,
    )

    codebook_variances = components.model.generative.codebook.variances

    print(f"\n{'=' * 65}")
    print("Experiment summary")
    print("  Completed epochs:", components.trainer.history[-1].epoch)
    print("  Best epoch:", state.best_epoch)
    print(
        "  Best validation Wake loss:",
        f"{state.best_validation_wake_loss:.6f}",
    )
    best_soft_commitment_label = (
        "  Best sum position-wise soft commitment MSE/dim:"
        if settings.codebook_structure == "spatial"
        else "  Best validation soft commitment MSE/dim:"
    )
    print(
        best_soft_commitment_label,
        f"{state.best_validation_soft_commitment_mse_per_dimension:.6f}",
    )
    print("  Best soft-commitment epoch:", state.best_soft_commitment_epoch)
    print(
        "  Best validation reconstruction NLL (nats/image):",
        f"{state.best_validation_reconstruction_nll:.6f}",
    )
    print(
        "  Best reconstruction-NLL epoch:",
        state.best_reconstruction_nll_epoch,
    )
    print(
        "  Final validation Wake loss:",
        f"{final_validation.validation_wake_loss:.6f}",
    )
    print(
        "  Final reconstruction NLL (nats/image):",
        f"{final_validation.reconstruction_nll:.6f}",
    )
    final_soft_commitment_label = (
        "  Final sum position-wise soft commitment MSE/dim:"
        if settings.codebook_structure == "spatial"
        else "  Final validation soft commitment MSE/dim:"
    )
    print(
        final_soft_commitment_label,
        f"{final_validation.recognition_soft_commitment_mse_per_dimension:.6f}",
    )
    print(
        "  Final categorical prior NLL:",
        f"{final_validation.categorical_prior_nll:.6f} nats/map",
    )
    print(
        "  Final aggregate posterior perplexity:",
        f"{final_validation.aggregate_posterior_perplexity:.2f}",
    )
    print(
        "  Final hard component utilization:",
        f"{final_validation.hard_components_used}/"
        f"{settings.num_components}",
    )
    print(
        "  Codebook variance min/mean/max:",
        f"{codebook_variances.min().item():.6f} / "
        f"{codebook_variances.mean().item():.6f} / "
        f"{codebook_variances.max().item():.6f}",
    )
    print(
        "  Best validation MI epoch:",
        state.best_mutual_information_epoch,
    )
    best_information_label = (
        "  Best sum of position-wise MI:"
        if settings.codebook_structure == "spatial"
        else "  Best validation MI:"
    )
    print(
        best_information_label,
        f"{state.best_validation_mutual_information:.6f} nats",
    )
    print_runtime_summary(state.epoch_runtime_seconds)

    print("\nPersistent experiment files")
    print("  Latest:", paths.latest)
    print("  Best:  ", paths.best_wake)
    print("  History:", paths.history)
    print("  Best mutual information:", paths.best_mutual_information)
    print("  Best soft commitment:", paths.best_soft_commitment)
    print("  Best reconstruction NLL:", paths.best_reconstruction_nll)

    return ExperimentRun(
        components=components,
        state=state,
        paths=paths,
    )
