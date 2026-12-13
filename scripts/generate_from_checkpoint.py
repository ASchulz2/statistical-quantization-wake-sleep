"""Interactively generate MNIST samples from a saved Wake-Sleep checkpoint.

The script loads only the model weights and experiment architecture metadata.
It does not construct training data loaders or restore optimizer state.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import torch

from statistical_wake_sleep.evaluation import plot_generation_comparison
from statistical_wake_sleep.experiment.config import ExperimentSettings
from statistical_wake_sleep.models import WakeSleepModel

DEFAULT_CHECKPOINT = Path(
    "runs/mnist_ws_seed42_m64_h128_bs256_online_moments_stratified_sleep/"
    "mnist_ws_seed42_mi_1_codebook_online_bs512_d0p99_mass1_vareps0p0001_"
    "sleep_stratified_sleepdiag_bs512_d0p99_mass1_netcfg_ee7d51307d/"
    "best.pt"
)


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

    for name in ("decoder_hidden_dims", "recognition_hidden_dims"):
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
) -> None:
    """Generate paired samples/probabilities and prompt for further rounds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    round_number = 1
    num_images = initial_num_images

    while True:
        scale_label = repr(float(standard_deviation_scale)).replace(".", "p")
        output_path = output_dir / (
            f"round_{round_number:04d}_n{num_images:04d}_std{scale_label}.png"
        )
        while output_path.exists():
            round_number += 1
            output_path = output_dir / (
                f"round_{round_number:04d}_n{num_images:04d}_std{scale_label}.png"
            )

        round_seed = seed + round_number - 1
        saved_path = plot_generation_comparison(
            model,
            output_path,
            num_images=num_images,
            columns=columns,
            seed=round_seed,
            standard_deviation_scale=standard_deviation_scale,
            device=device,
            image_shape=(1, 28, 28),
            checkpoint_label=f"{checkpoint_label} | round {round_number}",
        )
        print(
            f"Generated {num_images} sample/probability pairs in round "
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
        default=DEFAULT_CHECKPOINT,
        help=(
            "Training checkpoint to load. Defaults to the best validation-Wake "
            "checkpoint for the 400-epoch stratified-Sleep run."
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
    print(
        f"Architecture: M={settings.num_components}, "
        f"d_z={settings.latent_dim}, "
        f"codebook={settings.codebook_structure}, "
        f"decoder={settings.decoder_architecture}, "
        f"decoder_hidden={settings.decoder_hidden_dims}, "
        f"recognition={settings.recognition_hidden_dims}"
    )
    print(f"Categorical prior: {model.categorical_prior}")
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

    if model.categorical_prior == "pixelcnn":
        prior_generator = torch.Generator(device=device)
        prior_generator.manual_seed(args.seed + 104729)
        prior_assignments = model.generative.sample_component_indices(
            1024,
            generator=prior_generator,
        )
        prior_counts = torch.bincount(
            prior_assignments.reshape(-1),
            minlength=settings.num_components,
        ).to(dtype=torch.float64)
        prior = (prior_counts / prior_counts.sum()).cpu()
        print("Estimated pooled PixelCNN prior marginals (1024 maps):")
    else:
        prior = model.generative.codebook.prior_probs.detach().cpu()
        print("Most probable prior components:")

    top_count = min(8, prior.numel())
    probabilities, indices = torch.topk(prior, k=top_count)
    for index, probability in zip(
        indices.tolist(), probabilities.tolist(), strict=True
    ):
        print(f"  k={index:02d}: p(k)={probability:.4f}")

    run_interactive_generation(
        model,
        checkpoint_label=checkpoint_label,
        output_dir=output_dir,
        initial_num_images=args.num_images,
        columns=args.columns,
        seed=args.seed,
        standard_deviation_scale=args.standard_deviation_scale,
        device=device,
    )


if __name__ == "__main__":
    main()
