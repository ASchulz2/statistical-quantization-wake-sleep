
"""Generate persistent diagnostics and visualizations for an experiment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from statistical_wake_sleep.evaluation import (
    ComponentDigitAssociations,
    evaluate_component_digit_associations,
    evaluate_model,
    plot_codebook_gaussians,
    plot_component_generations,
    plot_component_mean_decodings,
    plot_component_probability_generations,
    plot_experiment_history,
    plot_generations,
    plot_prior_generation_comparison,
    plot_recognition_component_means,
    plot_reconstructions,
    plot_spatial_component_mean_decodings,
    plot_spatial_prior_map_generations,
    plot_shared_latent_posterior_maps,
)
from statistical_wake_sleep.experiment.reporting import (
    save_component_digit_table,
)

if TYPE_CHECKING:
    from statistical_wake_sleep.experiment.runner import ExperimentRun


@dataclass(frozen=True, slots=True)
class ExperimentArtifacts:
    """Paths to all generated plots and diagnostic tables."""

    plot_paths: dict[str, Path]
    component_digit_tables: dict[str, Path]


def _load_checkpoint_model(
    run: ExperimentRun,
    checkpoint_path: Path,
) -> torch.nn.Module:
    """Load checkpoint parameters into a copy of the experiment model."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Invalid checkpoint structure: {checkpoint_path}"
        )

    model_state = checkpoint.get("model_state_dict")

    if not isinstance(model_state, dict):
        raise ValueError(
            f"Checkpoint does not contain model_state_dict: "
            f"{checkpoint_path}"
        )

    model = deepcopy(run.components.model)
    model.load_state_dict(model_state)
    model.to(run.components.trainer.device)

    return model


def _save_component_digit_diagnostics(
    model: torch.nn.Module,
    run: ExperimentRun,
    suffix: str,
) -> Path:
    """Evaluate component-label associations and save the corresponding CSV."""
    associations: ComponentDigitAssociations = (
        evaluate_component_digit_associations(
            model,
            run.components.data.validation,
            num_shared_latent_samples=8,
            seed=int(run.components.experiment_config.get("seed", 42)),
        )
    )

    dataset_name = run.components.experiment_config.get("dataset", "MNIST")
    label_name = "digit" if dataset_name == "MNIST" else "class"
    csv_path = (
        run.paths.diagnostics
        / f"component_{label_name}_associations_{suffix}.csv"
    )

    save_component_digit_table(
        associations,
        csv_path,
        suffix,
        label_name=label_name,
    )

    return csv_path


def _plot_spatial_prior_diagnostics(
    model: torch.nn.Module,
    plots_dir: Path,
    *,
    seed: int,
    device: torch.device,
    image_shape: tuple[int, ...],
    checkpoint_label: str,
    filename_suffix: str,
    key_suffix: str = "",
) -> dict[str, Path]:
    """Add spatial map-level diagnostics for PixelCNN-based models."""
    if (
        getattr(model, "codebook_structure", None) != "spatial"
        or getattr(model, "categorical_prior", None) != "pixelcnn"
    ):
        return {}

    if getattr(model, "observation_model", "bernoulli") == "discretized_logistic":
        return {
            f"spatial_prior_map_generations{key_suffix}": (
                plot_spatial_prior_map_generations(
                    model,
                    plots_dir
                    / f"spatial_prior_map_generations_{filename_suffix}.png",
                    num_images=16,
                    columns=4,
                    seed=seed + 8,
                    device=device,
                    image_shape=image_shape,
                    checkpoint_label=checkpoint_label,
                )
            ),
        }

    return {
        f"spatial_component_mean_decodings{key_suffix}": (
            plot_spatial_component_mean_decodings(
                model,
                plots_dir
                / f"spatial_component_mean_decodings_{filename_suffix}.png",
                num_maps=16,
                columns=4,
                seed=seed + 7,
                device=device,
                image_shape=image_shape,
                checkpoint_label=checkpoint_label,
            )
        ),
        f"spatial_prior_map_generations{key_suffix}": (
            plot_spatial_prior_map_generations(
                model,
                plots_dir
                / f"spatial_prior_map_generations_{filename_suffix}.png",
                num_images=16,
                columns=4,
                seed=seed + 8,
                device=device,
                image_shape=image_shape,
                checkpoint_label=checkpoint_label,
            )
        ),
    }





def _plot_shared_latent_posterior_diagnostics(
    model: torch.nn.Module,
    run: ExperimentRun,
    *,
    checkpoint_label: str,
    filename_suffix: str,
    key_suffix: str = "",
) -> dict[str, Path]:
    """Plot selected posterior mean and standard-deviation maps of u."""
    if not getattr(model, "shared_latent_enabled", False):
        return {}

    settings = run.components.experiment_config
    return {
        f"shared_latent_posterior_maps{key_suffix}": (
            plot_shared_latent_posterior_maps(
                model,
                run.components.data.validation,
                run.paths.plots
                / f"shared_latent_posterior_maps_{filename_suffix}.png",
                num_images=4,
                num_channels=min(4, model.latent_dim),
                device=run.components.trainer.device,
                image_shape=tuple(settings.get("image_shape", (1, 28, 28))),
                checkpoint_label=checkpoint_label,
            )
        ),
    }


def _plot_best_wake_checkpoint(
    model: torch.nn.Module,
    run: ExperimentRun,
    epoch: int,
) -> dict[str, Path]:
    """Generate the complete diagnostic plot set for the best-Wake model."""
    settings = run.components.experiment_config
    seed = int(settings["seed"])
    device = run.components.trainer.device
    plots_dir = run.paths.plots

    label = f"Best validation-Wake checkpoint, epoch {epoch:02d}"
    image_shape = tuple(settings.get("image_shape", (1, 28, 28)))

    if getattr(model, "observation_model", "bernoulli") == "discretized_logistic":
        plot_paths = {
            "reconstructions": plot_reconstructions(
                model,
                run.components.data.validation,
                plots_dir / f"reconstructions_best_epoch_{epoch:02d}.png",
                num_images=8,
                seed=seed + 2,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
            ),
            "prior_generations": plot_generations(
                model,
                plots_dir / f"generations_prior_best_epoch_{epoch:02d}.png",
                num_images=32,
                columns=8,
                seed=seed + 3,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
            ),
        }
        plot_paths.update(
            _plot_spatial_prior_diagnostics(
                model,
                plots_dir,
                seed=seed,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
                filename_suffix=f"best_epoch_{epoch:02d}",
            )
        )
        plot_paths.update(
            _plot_shared_latent_posterior_diagnostics(
                model,
                run,
                checkpoint_label=label,
                filename_suffix=f"best_epoch_{epoch:02d}",
            )
        )
        return plot_paths

    plot_paths = {
        "reconstructions": plot_reconstructions(
            model,
            run.components.data.validation,
            plots_dir / f"reconstructions_best_epoch_{epoch:02d}.png",
            num_images=8,
            seed=seed + 2,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "prior_generations": plot_generations(
            model,
            plots_dir / f"generations_prior_best_epoch_{epoch:02d}.png",
            num_images=32,
            columns=8,
            seed=seed + 3,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "component_generations": plot_component_generations(
            model,
            plots_dir
            / f"generations_componentwise_best_epoch_{epoch:02d}.png",
            samples_per_component=2,
            columns=8,
            seed=seed + 4,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "prior_generation_comparison": plot_prior_generation_comparison(
            model,
            plots_dir
            / f"prior_generation_comparison_best_epoch_{epoch:02d}.png",
            num_images=16,
            columns=8,
            seed=seed + 5,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "component_mean_decodings": plot_component_mean_decodings(
            model,
            plots_dir
            / f"component_mean_decodings_best_epoch_{epoch:02d}.png",
            columns=8,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "component_probability_generations": (
            plot_component_probability_generations(
                model,
                plots_dir
                / f"component_probabilities_best_epoch_{epoch:02d}.png",
                samples_per_component=2,
                columns=8,
                seed=seed + 6,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
            )
        ),
    }

    if model.latent_dim == 2:
        plot_paths["codebook_gaussians"] = plot_codebook_gaussians(
            model,
            plots_dir
            / f"codebook_gaussians_best_epoch_{epoch:02d}.png",
            device=device,
            checkpoint_label=label,
        )
    else:
        print(
            "\nSkipping codebook Gaussian plot: "
            f"latent dimension is {model.latent_dim}, "
            "but the plot requires d=2."
        )

    plot_paths.update(
        _plot_spatial_prior_diagnostics(
            model,
            plots_dir,
            seed=seed,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
            filename_suffix=f"best_epoch_{epoch:02d}",
        )
    )
    plot_paths.update(
        _plot_shared_latent_posterior_diagnostics(
            model,
            run,
            checkpoint_label=label,
            filename_suffix=f"best_epoch_{epoch:02d}",
        )
    )
    return plot_paths


def _plot_best_mi_checkpoint(
    model: torch.nn.Module,
    run: ExperimentRun,
    epoch: int,
) -> dict[str, Path]:
    """Generate prior and component generation plots for the best-MI model."""
    settings = run.components.experiment_config
    seed = int(settings["seed"])
    device = run.components.trainer.device
    plots_dir = run.paths.plots

    label = f"Best validation-MI checkpoint, epoch {epoch:02d}"
    image_shape = tuple(settings.get("image_shape", (1, 28, 28)))

    if getattr(model, "observation_model", "bernoulli") == "discretized_logistic":
        plot_paths = {
            "prior_generations_best_mi": plot_generations(
                model,
                plots_dir
                / f"generations_prior_best_mi_epoch_{epoch:02d}.png",
                num_images=32,
                columns=8,
                seed=seed + 3,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
            ),
        }
        plot_paths.update(
            _plot_spatial_prior_diagnostics(
                model,
                plots_dir,
                seed=seed,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
                filename_suffix=f"best_mi_epoch_{epoch:02d}",
                key_suffix="_best_mi",
            )
        )
        plot_paths.update(
            _plot_shared_latent_posterior_diagnostics(
                model,
                run,
                checkpoint_label=label,
                filename_suffix=f"best_mi_epoch_{epoch:02d}",
                key_suffix="_best_mi",
            )
        )
        return plot_paths

    plot_paths = {
        "prior_generations_best_mi": plot_generations(
            model,
            plots_dir
            / f"generations_prior_best_mi_epoch_{epoch:02d}.png",
            num_images=32,
            columns=8,
            seed=seed + 3,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "component_generations_best_mi": plot_component_generations(
            model,
            plots_dir
            / f"generations_componentwise_best_mi_epoch_{epoch:02d}.png",
            samples_per_component=2,
            columns=8,
            seed=seed + 4,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
        ),
        "prior_generation_comparison_best_mi": (
            plot_prior_generation_comparison(
                model,
                plots_dir
                / f"prior_generation_comparison_best_mi_epoch_{epoch:02d}.png",
                num_images=16,
                columns=8,
                seed=seed + 5,
                device=device,
                image_shape=image_shape,
                checkpoint_label=label,
            )
        ),
    }

    plot_paths.update(
        _plot_spatial_prior_diagnostics(
            model,
            plots_dir,
            seed=seed,
            device=device,
            image_shape=image_shape,
            checkpoint_label=label,
            filename_suffix=f"best_mi_epoch_{epoch:02d}",
            key_suffix="_best_mi",
        )
    )
    plot_paths.update(
        _plot_shared_latent_posterior_diagnostics(
            model,
            run,
            checkpoint_label=label,
            filename_suffix=f"best_mi_epoch_{epoch:02d}",
            key_suffix="_best_mi",
        )
    )
    return plot_paths


def generate_experiment_artifacts(
    run: ExperimentRun,
) -> ExperimentArtifacts:
    """Generate history plots, checkpoint diagnostics, and sample figures.

    The best-Wake and best-MI checkpoints are evaluated independently.
    The live model stored in ``run.components`` is never modified.
    """
    if not run.paths.history.is_file():
        raise FileNotFoundError(
            f"Experiment history not found: {run.paths.history}"
        )

    if not run.paths.best_wake.is_file():
        raise FileNotFoundError(
            f"Best-Wake checkpoint not found: {run.paths.best_wake}"
        )

    run.paths.plots.mkdir(parents=True, exist_ok=True)
    run.paths.diagnostics.mkdir(parents=True, exist_ok=True)

    plot_paths = plot_experiment_history(
        run.paths.history,
        output_dir=run.paths.plots,
    )

    component_digit_tables: dict[str, Path] = {}

    best_wake_model = _load_checkpoint_model(
        run,
        run.paths.best_wake,
    )

    # Histories created before recognition component-mean diagnostics were
    # introduced cannot supply the geometry plot. Re-evaluate the best-Wake
    # checkpoint against the experiment's validation split in that case.
    if (
        "recognition_component_means" not in plot_paths
        and best_wake_model.latent_dim == 2
    ):
        settings = run.components.experiment_config
        validation_metrics = evaluate_model(
            best_wake_model,
            run.components.data.validation,
            device=run.components.trainer.device,
            seed=int(settings["seed"]) + 1,
            num_posterior_samples=int(
                settings.get("num_posterior_samples", 1)
            ),
            wake_codebook_estimator=settings.get(
                "wake_codebook_estimator",
                "sampled",
            ),
        )
        plot_paths["recognition_component_means"] = (
            plot_recognition_component_means(
                validation_metrics.recognition_component_mean_vectors,
                validation_metrics.recognition_global_mean_vector,
                validation_metrics.aggregate_posterior_probs,
                run.paths.plots / "recognition_component_means.png",
                checkpoint_label=(
                    "best validation-Wake checkpoint, "
                    f"epoch {run.state.best_epoch:02d}"
                ),
            )
        )

    best_wake_suffix = (
        f"best_wake_epoch_{run.state.best_epoch:02d}"
    )

    component_digit_tables["best_wake"] = (
        _save_component_digit_diagnostics(
            best_wake_model,
            run,
            best_wake_suffix,
        )
    )

    plot_paths.update(
        _plot_best_wake_checkpoint(
            best_wake_model,
            run,
            run.state.best_epoch,
        )
    )

    del best_wake_model

    if run.paths.best_mutual_information.is_file():
        best_mi_model = _load_checkpoint_model(
            run,
            run.paths.best_mutual_information,
        )

        best_mi_suffix = (
            f"best_mi_epoch_{run.state.best_mutual_information_epoch:02d}"
        )

        component_digit_tables["best_mi"] = (
            _save_component_digit_diagnostics(
                best_mi_model,
                run,
                best_mi_suffix,
            )
        )

        plot_paths.update(
            _plot_best_mi_checkpoint(
                best_mi_model,
                run,
                run.state.best_mutual_information_epoch,
            )
        )

        del best_mi_model

    print("\nExperiment plots")
    for name, path in plot_paths.items():
        print(f"  {name}: {path}")

    print("\nComponent-label diagnostic tables")
    for name, path in component_digit_tables.items():
        print(f"  {name}: {path}")

    return ExperimentArtifacts(
        plot_paths=plot_paths,
        component_digit_tables=component_digit_tables,
    )
