
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from statistical_wake_sleep.data import (
    MNISTConfig,
    create_mnist_dataloaders,
)
from statistical_wake_sleep.evaluation import evaluate_model
from statistical_wake_sleep.models import WakeSleepModel

CHECKPOINT_DIRS = {
    "MI=0.5": Path(
        "comparison_disabled_wake_online_moments"
        "/mnist_ws_seed42_mi_0p5_init_posterior_codebook_"
        "wake_disabled_codebook_online_bs128_d0p99_mass1_vareps0p0001"
    ),
    "MI=0.0": Path(
        "comparison_disabled_wake_online_moments_mi0"
        "/mnist_ws_seed42_init_posterior_codebook_"
        "wake_disabled_codebook_online_bs128_d0p99_mass1_vareps0p0001"
    ),
}

CHECKPOINT_NAMES = (
    "best.pt",
    "best_mutual_information.pt",
    "latest.pt",
)

CONFIG_KEYS = (
    "seed",
    "batch_size",
    "validation_fraction",
    "num_components",
    "latent_dim",
    "observation_dim",
    "num_posterior_samples",
    "decoder_hidden_dims",
    "recognition_hidden_dims",
    "categorical_prior",
    "wake_codebook_estimator",
)


def load_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint: {path}")

    config = checkpoint.get("extra_state", {}).get("experiment_config")
    if not isinstance(config, dict):
        raise ValueError(f"Missing experiment configuration in {path}")

    return checkpoint


def normalized_config_value(config: dict, key: str):
    value = config[key]
    if key in {"decoder_hidden_dims", "recognition_hidden_dims"}:
        return tuple(value)
    return value


def validate_configs(reference: dict, candidate: dict, path: Path) -> None:
    for key in CONFIG_KEYS:
        if key not in reference or key not in candidate:
            raise ValueError(f"Missing configuration field '{key}' in {path}")

        if normalized_config_value(reference, key) != (
            normalized_config_value(candidate, key)
        ):
            raise ValueError(
                f"Configuration mismatch for '{key}' in {path}"
            )


def create_model(config: dict, device: torch.device) -> WakeSleepModel:
    model = WakeSleepModel(
        num_components=int(config["num_components"]),
        latent_dim=int(config["latent_dim"]),
        observation_dim=int(config["observation_dim"]),
        decoder_hidden_dims=tuple(config["decoder_hidden_dims"]),
        recognition_hidden_dims=tuple(config["recognition_hidden_dims"]),
        learnable_prior=config["categorical_prior"] == "learned",
    )

    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate soft commitment and conditional Gaussian KL."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("comparison_variance_decomposition_20261206.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("comparison_regularizer_diagnostics_20261206.json"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading MNIST if it is not already present.",
    )
    args = parser.parse_args()

    if args.source.resolve() == args.output.resolve():
        parser.error("Output must differ from the source JSON file.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    if not args.source.is_file():
        raise FileNotFoundError(f"Source JSON not found: {args.source}")

    payload = json.loads(args.source.read_text(encoding="utf-8"))

    if not isinstance(payload, dict) or not isinstance(
        payload.get("runs"), dict
    ):
        raise ValueError("Source JSON must contain a 'runs' object.")

    expected_runs = set(CHECKPOINT_DIRS)
    if set(payload["runs"]) != expected_runs:
        raise ValueError(
            f"Expected runs {sorted(expected_runs)}, "
            f"received {sorted(payload['runs'])}."
        )

    # Read a reference configuration before creating the validation loader.
    reference_path = CHECKPOINT_DIRS["MI=0.5"] / "latest.pt"
    reference_checkpoint = load_checkpoint(reference_path)
    reference_config = reference_checkpoint["extra_state"]["experiment_config"]

    # Preserve the original experiment's device when available.
    saved_device = str(reference_config.get("device", "cpu"))

    if args.device == "auto":
        if saved_device.startswith("cuda") and torch.cuda.is_available():
            device = torch.device(saved_device)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    seed = int(reference_config["seed"])
    batch_size = int(reference_config["batch_size"])
    validation_fraction = float(reference_config["validation_fraction"])
    num_posterior_samples = int(
        reference_config["num_posterior_samples"]
    )
    wake_estimator = reference_config["wake_codebook_estimator"]

    if wake_estimator not in {"sampled", "analytic", "disabled"}:
        raise ValueError(f"Invalid Wake estimator: {wake_estimator}")

    print("Evaluation configuration")
    print("  Device:", device)
    print("  MNIST seed:", seed)
    print("  Batch size:", batch_size)
    print("  Validation fraction:", validation_fraction)
    print("  Evaluation seed:", seed + 1)
    print("  Posterior samples:", num_posterior_samples)
    print("  Wake estimator:", wake_estimator)

    # Recreate the same deterministic validation split and binarization.
    data = create_mnist_dataloaders(
        MNISTConfig(
            data_dir=args.data_dir,
            batch_size=batch_size,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=0,
            download=args.download,
            pin_memory=device.type == "cuda",
        )
    )

    results = []

    for run_name, directory in CHECKPOINT_DIRS.items():
        run_record = payload["runs"][run_name]
        checkpoint_records = run_record.get("checkpoints")

        if not isinstance(checkpoint_records, dict):
            raise ValueError(f"Missing checkpoint records for {run_name}")

        for checkpoint_name in CHECKPOINT_NAMES:
            checkpoint_path = directory / checkpoint_name
            checkpoint = (
                reference_checkpoint
                if checkpoint_path == reference_path
                else load_checkpoint(checkpoint_path)
            )

            config = checkpoint["extra_state"]["experiment_config"]
            validate_configs(reference_config, config, checkpoint_path)

            model = create_model(config, device)
            model.load_state_dict(
                checkpoint["model_state_dict"],
                strict=True,
            )
            model.eval()

            metrics = evaluate_model(
                model,
                data.validation,
                device=device,
                seed=seed + 1,
                num_posterior_samples=num_posterior_samples,
                wake_codebook_estimator=wake_estimator,
            )

            if checkpoint_name not in checkpoint_records:
                raise ValueError(
                    f"Missing JSON entry {run_name}/{checkpoint_name}"
                )

            entry = checkpoint_records[checkpoint_name]
            if not isinstance(entry.get("metrics"), dict):
                raise ValueError(
                    f"Missing metrics object for {run_name}/{checkpoint_name}"
                )

            metric_dict = asdict(metrics)
            entry["metrics"].update(metric_dict)

            row = {
                "run": run_name,
                "checkpoint": checkpoint_name,
                "epoch": checkpoint["completed_epochs"],
                "commitment": metrics.recognition_soft_commitment_mse_per_dimension,
                "kl": metrics.recognition_conditional_gaussian_kl_nats,
                "kl_per_dim": (
                    metrics.recognition_conditional_gaussian_kl_nats_per_dimension
                ),
                "perplexity": metrics.aggregate_posterior_perplexity,
                "mutual_information": metrics.mutual_information_x_k_nats,
                "marginal_variance": (
                    metrics.recognition_marginal_posterior_variance_mean
                ),
            }
            results.append(row)

            print(
                f"\n{run_name:7s} | {checkpoint_name:28s} "
                f"| epoch {row['epoch']:2d}"
            )
            print(f"  Soft commitment MSE/dim: {row['commitment']:.6f}")
            print(f"  Conditional Gaussian KL: {row['kl']:.6f} nats")
            print(f"  Conditional Gaussian KL/dim: {row['kl_per_dim']:.6f}")
            print(f"  Posterior perplexity: {row['perplexity']:.3f}")
            print(f"  Mutual information: {row['mutual_information']:.4f} nats")
            print(f"  Marginal posterior variance: {row['marginal_variance']:.4f}")

            del model
            del checkpoint

        print(f"\nCompleted: {run_name}")

    payload["regularizer_diagnostic_evaluation"] = {
        "validation_split": "MNIST training split",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "binarization": "fixed, deterministic",
        "evaluation_seed": seed + 1,
        "num_posterior_samples": num_posterior_samples,
        "wake_codebook_estimator": wake_estimator,
        "device": str(device),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = args.output.with_name(args.output.name + ".tmp")

    temporary_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(args.output)

    print("\n" + "=" * 72)
    print(f"Saved updated results: {args.output}")
    print(f"Evaluated checkpoints: {len(results)}")


if __name__ == "__main__":
    main()
