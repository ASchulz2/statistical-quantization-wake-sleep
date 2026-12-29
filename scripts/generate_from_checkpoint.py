"""Interactively generate samples from a saved Wake-Sleep checkpoint.

The script loads model weights and experiment architecture metadata. It
supports the Bernoulli grayscale models and native RGB discretized-logistic
CIFAR-10 checkpoints without constructing training data loaders or restoring
optimizer state.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from statistical_wake_sleep.evaluation import (
    plot_generation_comparison,
    plot_spatial_prior_map_generations,
)
from statistical_wake_sleep.experiment.config import ExperimentSettings
from statistical_wake_sleep.models import WakeSleepModel


def _settings_from_checkpoint_config(
    experiment_config: dict[str, Any],
) -> ExperimentSettings:
    """Reconstruct validated architecture settings from checkpoint metadata."""
    if not isinstance(experiment_config, dict):
        raise TypeError("Checkpoint experiment_config must be a dictionary.")

    allowed_fields = {field.name for field in fields(ExperimentSettings)}
    settings_values = {
        name: value
        for name, value in experiment_config.items()
        if name in allowed_fields
    }

    for name in (
        "decoder_hidden_dims",
        "recognition_hidden_dims",
        "recognition_conv_channels",
        "decoder_conv_channels",
    ):
        if name in settings_values:
            dimensions = settings_values[name]
            if not isinstance(dimensions, (list, tuple)):
                raise ValueError(f"{name} must be a list or tuple.")
            settings_values[name] = tuple(dimensions)

    if "data_dir" in settings_values:
        settings_values["data_dir"] = Path(settings_values["data_dir"])

    try:
        return ExperimentSettings(**settings_values)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Checkpoint contains invalid or unsupported experiment settings."
        ) from exc


def _create_model(
    settings: ExperimentSettings,
    experiment_config: dict[str, Any],
) -> WakeSleepModel:
    """Create the exact model architecture recorded in the checkpoint."""
    categorical_prior = experiment_config.get("categorical_prior", "learned")
    if categorical_prior not in {"learned", "uniform", "pixelcnn"}:
        raise ValueError(
            "Checkpoint categorical_prior must be learned, uniform, or pixelcnn."
        )

    return WakeSleepModel(
        num_components=settings.num_components,
        latent_dim=settings.latent_dim,
        observation_dim=settings.observation_dim,
        decoder_hidden_dims=settings.decoder_hidden_dims,
        decoder_architecture=settings.decoder_architecture,
        recognition_hidden_dims=settings.recognition_hidden_dims,
        recognition_architecture=settings.recognition_architecture,
        codebook_structure=settings.codebook_structure,
        categorical_prior=categorical_prior,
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
        shared_latent=settings.shared_latent,
        pixelcnn_condition_on_shared_latents=(
            settings.pixelcnn_condition_on_shared_latents
        ),
        shared_conditioning_layers=settings.shared_conditioning_layers,
        image_shape=settings.image_shape,
        observation_model=settings.observation_model,
        decoder_num_mixtures=settings.decoder_num_mixtures,
        learnable_prior=categorical_prior == "learned",
        recognition_activation=settings.recognition_activation,
        recognition_weight_init=settings.recognition_weight_init,
        recognition_bias_init=settings.recognition_bias_init,
        recognition_bias_value=settings.recognition_bias_value,
        recognition_head_weight_init=settings.recognition_head_weight_init,
        recognition_head_bias_init=settings.recognition_head_bias_init,
        recognition_head_bias_value=settings.recognition_head_bias_value,
        recognition_negative_slope=settings.recognition_negative_slope,
        decoder_activation=settings.decoder_activation,
        decoder_weight_init=settings.decoder_weight_init,
        decoder_bias_init=settings.decoder_bias_init,
        decoder_bias_value=settings.decoder_bias_value,
        decoder_output_weight_init=settings.decoder_output_weight_init,
        decoder_output_bias_init=settings.decoder_output_bias_init,
        decoder_output_bias_value=settings.decoder_output_bias_value,
        decoder_negative_slope=settings.decoder_negative_slope,
    )


def load_generation_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[WakeSleepModel, int, ExperimentSettings]:
    """Load a trusted local training checkpoint for generation."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint: expected a dictionary.")

    extra_state = checkpoint.get("extra_state")
    if not isinstance(extra_state, dict):
        raise ValueError("Checkpoint is missing extra_state metadata.")

    experiment_config = extra_state.get("experiment_config")
    if not isinstance(experiment_config, dict):
        raise ValueError(
            "Checkpoint is missing extra_state.experiment_config; "
            "the model architecture cannot be reconstructed safely."
        )

    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise ValueError("Checkpoint is missing model_state_dict.")

    settings = _settings_from_checkpoint_config(experiment_config)
    model = _create_model(settings, experiment_config)
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    model.eval()

    completed_epochs = checkpoint.get("completed_epochs", 0)
    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs < 0
    ):
        raise ValueError("Checkpoint contains an invalid completed_epochs value.")

    return model, completed_epochs, settings


def _resolve_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available.")
    return device


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _nonnegative_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc

    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def _nonnegative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc

    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def _report_prior_diagnostics(
    model: WakeSleepModel,
    settings: ExperimentSettings,
    *,
    device: torch.device,
    seed: int,
    num_prior_maps: int,
) -> None:
    """Report prior probabilities without treating PixelCNN as factorized."""
    if model.categorical_prior == "pixelcnn":
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + 104729)
        with torch.no_grad():
            shared_latents = None
            if model.shared_latent_enabled:
                codebook = model.generative.codebook
                shared_latents = model.generative.shared_latent_prior.sample(
                    num_prior_maps,
                    device=device,
                    dtype=codebook.means.dtype,
                    generator=generator,
                )
            assignments = model.generative.sample_component_indices(
                num_prior_maps,
                shared_latents=shared_latents,
                generator=generator,
            )

        expected_shape = (num_prior_maps, model.num_latent_positions)
        if tuple(assignments.shape) != expected_shape:
            raise RuntimeError(
                "PixelCNN returned component assignments with shape "
                f"{tuple(assignments.shape)}, expected {expected_shape}."
            )

        counts_by_position = torch.stack(
            [
                torch.bincount(
                    assignments[:, position],
                    minlength=settings.num_components,
                )
                for position in range(model.num_latent_positions)
            ]
        ).to(dtype=torch.float64)
        probabilities_by_position = counts_by_position / num_prior_maps
        pooled_probabilities = probabilities_by_position.mean(dim=0).cpu()
        position_entropies = -(
            probabilities_by_position
            * probabilities_by_position.clamp_min(
                torch.finfo(probabilities_by_position.dtype).tiny
            ).log()
        ).sum(dim=-1)
        position_perplexities = position_entropies.exp()

        print(
            "Estimated PixelCNN position-wise marginal statistics "
            f"({num_prior_maps} ancestral maps):"
        )
        print(
            "  Marginal perplexity across positions (mean/min/max): "
            f"{position_perplexities.mean().item():.2f} / "
            f"{position_perplexities.min().item():.2f} / "
            f"{position_perplexities.max().item():.2f}"
        )
        print(
            "  Pooled component frequencies are averaged over positions; "
            "they are descriptive marginals, not a factorized map prior."
        )
        probabilities = pooled_probabilities
        probability_label = "mean-site frequency"
    else:
        probabilities = model.generative.codebook.prior_probs.detach().cpu()
        probability_label = "p(k)"
        print("Shared categorical prior probabilities:")

    top_count = min(8, probabilities.numel())
    top_probabilities, indices = torch.topk(probabilities, k=top_count)
    for index, probability in zip(
        indices.tolist(), top_probabilities.tolist(), strict=True
    ):
        print(f"  k={index:02d}: {probability_label}={probability:.4f}")


def run_interactive_generation(
    model: WakeSleepModel,
    *,
    checkpoint_label: str,
    output_dir: Path,
    initial_num_images: int,
    columns: int,
    seed: int,
    standard_deviation_scale: float = 1.0,
    device: torch.device,
    image_shape: tuple[int, ...] | None = None,
) -> None:
    """Generate prior samples and prompt for further interactive rounds.

    Image geometry defaults to the model metadata, with 28 x 28 grayscale
    retained as the fallback for legacy MLP checkpoints.
    """
    if image_shape is None:
        image_shape = model.image_shape or (1, 28, 28)

    output_dir.mkdir(parents=True, exist_ok=True)
    round_number = 1
    num_images = initial_num_images
    is_spatial_pixelcnn = (
        model.codebook_structure == "spatial"
        and model.categorical_prior == "pixelcnn"
    )

    while True:
        scale_label = repr(float(standard_deviation_scale)).replace(".", "p")
        spatial_suffix = "_spatial_maps" if is_spatial_pixelcnn else ""
        output_path = output_dir / (
            f"round_{round_number:04d}_n{num_images:04d}_"
            f"std{scale_label}{spatial_suffix}.png"
        )
        while output_path.exists():
            round_number += 1
            output_path = output_dir / (
                f"round_{round_number:04d}_n{num_images:04d}_"
                f"std{scale_label}{spatial_suffix}.png"
            )

        round_seed = seed + round_number - 1
        if is_spatial_pixelcnn:
            saved_path = plot_spatial_prior_map_generations(
                model,
                output_path,
                num_images=num_images,
                columns=columns,
                seed=round_seed,
                standard_deviation_scale=standard_deviation_scale,
                device=device,
                image_shape=image_shape,
                checkpoint_label=f"{checkpoint_label} | round {round_number}",
            )
            print(
                f"Generated {num_images} PixelCNN maps and observation grids "
                f"in round {round_number} "
                f"(std scale {standard_deviation_scale:g}): {saved_path}"
            )
        else:
            saved_path = plot_generation_comparison(
                model,
                output_path,
                num_images=num_images,
                columns=columns,
                seed=round_seed,
                standard_deviation_scale=standard_deviation_scale,
                device=device,
                image_shape=image_shape,
                checkpoint_label=f"{checkpoint_label} | round {round_number}",
            )
            output_description = (
                "RGB prior samples"
                if model.observation_model == "discretized_logistic"
                else "sample/probability pairs"
            )
            print(
                f"Generated {num_images} {output_description} in round "
                f"{round_number} (std scale {standard_deviation_scale:g}): "
                f"{saved_path}"
            )

        while True:
            try:
                response = input(
                    "Number of images for another round "
                    "(press Enter or type 'q' to quit): "
                ).strip()
            except EOFError:
                print("\nInput stream closed. Ending generation.")
                return

            if response.lower() in {"", "q", "quit", "exit"}:
                print("Generation finished.")
                return

            try:
                next_num_images = int(response)
            except ValueError:
                print("Please enter a positive integer, or press Enter to quit.")
                continue

            if next_num_images <= 0:
                print("Please enter a positive integer, or press Enter to quit.")
                continue

            while True:
                try:
                    scale_response = input(
                        "Latent standard-deviation scale "
                        f"[{standard_deviation_scale:g}] (Enter keeps it): "
                    ).strip()
                except EOFError:
                    print("\nInput stream closed. Ending generation.")
                    return

                if not scale_response:
                    next_standard_deviation_scale = standard_deviation_scale
                    break

                try:
                    next_standard_deviation_scale = float(scale_response)
                except ValueError:
                    print("Please enter a finite nonnegative number.")
                    continue

                if (
                    not math.isfinite(next_standard_deviation_scale)
                    or next_standard_deviation_scale < 0.0
                ):
                    print("Please enter a finite nonnegative number.")
                    continue
                break

            num_images = next_num_images
            standard_deviation_scale = next_standard_deviation_scale
            round_number += 1
            break


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactively generate samples from a trained Wake-Sleep model."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help=(
            "Training checkpoint to load, for example best.pt, "
            "best_mutual_information.pt, or latest.pt."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for generated PNG grids. Defaults to "
            "<checkpoint-folder>/interactive_generations."
        ),
    )
    parser.add_argument(
        "--num-images",
        type=_positive_integer,
        default=32,
        help="Number of images in the initial generation round (default: 32).",
    )
    parser.add_argument(
        "--columns",
        type=_positive_integer,
        default=8,
        help="Number of columns in each image grid (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=_nonnegative_integer,
        default=45,
        help="Seed for generation; each additional round uses the next seed.",
    )
    parser.add_argument(
        "--std-scale",
        type=_nonnegative_float,
        default=1.0,
        dest="standard_deviation_scale",
        help=(
            "Scale applied to each codebook standard deviation before decoding "
            "(default: 1.0; 0 decodes component means)."
        ),
    )
    parser.add_argument(
        "--prior-diagnostic-maps",
        type=_positive_integer,
        default=1024,
        help=(
            "Number of ancestral PixelCNN maps used to estimate position-wise "
            "prior marginals (default: 1024)."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    device = _resolve_device(args.device)

    model, completed_epochs, settings = load_generation_model(
        args.checkpoint,
        device,
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.checkpoint.expanduser().parent / "interactive_generations"
    )
    checkpoint_label = (
        f"{args.checkpoint.name}, epoch {completed_epochs}"
    )

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Completed epochs in checkpoint: {completed_epochs}")
    print(f"Dataset: {settings.dataset}")
    print(
        f"Observation model: {settings.observation_model}; "
        f"image shape: {settings.image_shape}; "
        f"observation dimension: {settings.observation_dim}"
    )
    if settings.observation_model == "discretized_logistic":
        print(
            "Logistic mixture components per pixel: "
            f"{settings.decoder_num_mixtures}"
        )
    print(
        f"Model: M={settings.num_components}, "
        f"d_z={settings.latent_dim}, "
        f"positions={model.num_latent_positions}, "
        f"codebook={settings.codebook_structure}"
    )
    recognition_depth = (
        f"conv_layers={settings.recognition_conv_layers}"
        if settings.recognition_architecture == "conv"
        else f"hidden_layers={len(settings.recognition_hidden_dims)}"
    )
    decoder_depth = (
        f"conv_layers={settings.decoder_conv_layers}"
        if settings.decoder_architecture == "conv"
        else f"hidden_layers={len(settings.decoder_hidden_dims)}"
    )
    print(
        "Recognition network: "
        f"{settings.recognition_architecture}, "
        f"hidden={settings.recognition_hidden_dims}, "
        f"{recognition_depth}, "
        f"activation={settings.recognition_activation}, "
        f"weight_init={settings.recognition_weight_init}, "
        f"bias_init={settings.recognition_bias_init}, "
        f"head_weight_init={settings.recognition_head_weight_init}, "
        f"head_bias_init={settings.recognition_head_bias_init}"
    )
    print(
        "Generative decoder: "
        f"{settings.decoder_architecture}, "
        f"hidden={settings.decoder_hidden_dims}, "
        f"{decoder_depth}, "
        f"activation={settings.decoder_activation}, "
        f"weight_init={settings.decoder_weight_init}, "
        f"bias_init={settings.decoder_bias_init}, "
        f"output_weight_init={settings.decoder_output_weight_init}, "
        f"output_bias_init={settings.decoder_output_bias_init}"
    )
    print(f"Categorical prior: {model.categorical_prior}")
    print(f"Shared spatial latent: {model.shared_latent_enabled}")
    if model.shared_latent_enabled:
        print(
            "PixelCNN conditioned on shared latent: "
            f"{model.pixelcnn_condition_on_shared_latents}"
        )
        print(
            "Shared-latent conditioning layers: "
            f"{model.shared_conditioning_layers}"
        )
    if model.categorical_prior == "pixelcnn":
        print(
            "PixelCNN architecture: "
            f"{settings.prior_hidden_channels} channels, "
            f"{settings.prior_layers} masked residual layers"
        )
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    print(
        "Latent standard-deviation scale: "
        f"{args.standard_deviation_scale:g}"
    )

    _report_prior_diagnostics(
        model,
        settings,
        device=device,
        seed=args.seed,
        num_prior_maps=args.prior_diagnostic_maps,
    )

    run_interactive_generation(
        model,
        checkpoint_label=checkpoint_label,
        output_dir=output_dir,
        initial_num_images=args.num_images,
        columns=args.columns,
        seed=args.seed,
        standard_deviation_scale=args.standard_deviation_scale,
        device=device,
        image_shape=settings.image_shape,
    )


if __name__ == "__main__":
    main()
