
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

from statistical_wake_sleep.checkpointing import (
    load_checkpoint,
    save_checkpoint,
)
from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.data import (
    MNISTConfig,
    create_mnist_dataloaders,
)
from statistical_wake_sleep.evaluation import (
    ValidationMetrics,
    evaluate_component_digit_associations,
    evaluate_model,
    plot_codebook_gaussians,
    plot_component_generations,
    plot_component_mean_decodings,
    plot_component_probability_generations,
    plot_experiment_history,
    plot_generations,
    plot_prior_generation_comparison,
    plot_reconstructions,
)
from statistical_wake_sleep.initialization import (
    collect_posterior_statistics,
    load_recognition_warmup_checkpoint,
    load_stage2_checkpoint,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.reproducibility import seed_everything
from statistical_wake_sleep.training import (
    EpochMetrics,
    WakeSleepTrainer,
)


def positive_int(value: str) -> int:
    """Parse a positive integer command-line argument."""
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Value must be an integer."
        ) from error

    if result <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")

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

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the statistical Wake-Sleep MNIST model."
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

    parser.add_argument(
        "--epochs",
        type=positive_int,
        default=10,
        help="Total target number of epochs (default: 10).",
    )

    parser.add_argument(
        "--categorical-prior",
        choices=("learned", "uniform"),
        default="learned",
        help="Categorical prior mode (default: learned).",
    )

    parser.add_argument(
        "--mutual-information-weight",
        type=nonnegative_float,
        default=0.0,
        help=(
            "Weight beta in the recognition objective "
            "L_sleep - beta * I_q(X;K) (default: 0, disabled)."
        ),
    )

    parser.add_argument(
        "--initialization",
        choices=(
            "random",
            "stage1",
            "pixel-bias",
            "recognition-only",
            "posterior-codebook",
            "posterior-codebook",
            "stage2-checkpoint",
        ),
        default="random",
        help=(
            "Initialization strategy: random baseline, full Stage 1, "
            "pixel-bias-only, recognition-only, or posterior-codebook "
            "initialization from recognition posterior moments "
            "(default: random)."
        ),
    )

    parser.add_argument(
    "--codebook-warmup-checkpoint",
    type=Path,
    default=Path(
        "checkpoints/mnist_ws_seed42_mi_0p5_init_recognition_only/"
        "best_mutual_information.pt"
    ),
    help="Recognition warm-up checkpoint used for Stage 2.",
)

    parser.add_argument(
        "--codebook-shrinkage-strength",
        type=nonnegative_float,
        default=10.0,
        help="Pseudo-count controlling codebook moment shrinkage (default: 10).",
    )

    parser.add_argument(
        "--wake-codebook-estimator",
        choices=("sampled", "analytic"),
        default="sampled",
        help="Wake codebook estimator (default: sampled).",
    )

    parser.add_argument(
        "--stage2-checkpoint",
        type=Path,
        default=Path(
            "checkpoints/mnist_ws_seed42_mi_0p5_init_posterior_codebook/"
            "best_mutual_information.pt"
        ),
        help="Stage 2 best-MI checkpoint used to initialize Stage 3.",
    )

    args = parser.parse_args()

    if args.initialization == "posterior-codebook":
        if args.categorical_prior != "learned":
            parser.error(
                "posterior-codebook initialization requires "
                "--categorical-prior learned."
            )

        if not math.isclose(
            args.mutual_information_weight,
            0.5,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            parser.error(
                "posterior-codebook initialization currently requires "
                "--mutual-information-weight 0.5."
            )

    # Independent Stage 3 validation
    if args.initialization == "stage2-checkpoint":
        if args.categorical_prior != "learned":
            parser.error("Stage 3 requires a learned categorical prior.")

        if not math.isclose(
            args.mutual_information_weight,
            0.5,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            parser.error(
                "Stage 3 requires --mutual-information-weight 0.5."
            )

    elif args.wake_codebook_estimator != "sampled":
        parser.error(
            "The analytic estimator currently requires "
            "--initialization stage2-checkpoint."
        )

    elif args.wake_codebook_estimator != "sampled":
        parser.error(
            "The analytic estimator currently requires "
            "--initialization stage2-checkpoint."
        )

    return args


def check_finite_values(
    model: WakeSleepModel,
    training_metrics: EpochMetrics,
    validation_metrics: ValidationMetrics,
) -> None:
    """Check training metrics and model parameters for numerical stability."""
    metrics = {
        "Training Wake loss": training_metrics.wake_loss,
        "Training Sleep loss": training_metrics.sleep_loss,
        "Validation Wake loss": validation_metrics.validation_wake_loss,
        "Reconstruction NLL": validation_metrics.reconstruction_nll,
        "Training mutual information": training_metrics.mutual_information,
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
) -> None:
    """Print training and validation metrics for one epoch."""
    print(f"\n{'=' * 65}")
    print(f"Epoch {training_metrics.epoch}")

    print("\nTraining")
    print(f"  Wake loss:                 {training_metrics.wake_loss:.6f}")
    print(f"  Sleep loss:                {training_metrics.sleep_loss:.6f}")
    print(
        "  Mutual information:       "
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
        f"{validation_metrics.reconstruction_nll / 784:.6f}"
    )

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
        f" {validation_metrics.hard_components_used}/32"
    )

    print("\nCategorical prior")
    print(
        "  Prior entropy:             "
        f"{validation_metrics.prior_entropy_nats:.4f} nats"
    )
    print(
        "  Prior perplexity:          "
        f"{validation_metrics.prior_perplexity:.2f}"
    )

    print("\nStatistical codebook")
    print(
        "  Variance min/mean/max:      "
        f"{validation_metrics.codebook_variance_min:.4f} / "
        f"{validation_metrics.codebook_variance_mean:.4f} / "
        f"{validation_metrics.codebook_variance_max:.4f}"
    )

    print(
        "  Mutual information I_q(X;K): "
        f"{validation_metrics.mutual_information_x_k_nats:.4f} nats"
    )
    print(
        "  KL(q_bar(K) || p_pi(K)):    "
        f"{validation_metrics.aggregate_posterior_prior_kl_nats:.4f} nats"
    )


def print_component_diagnostics(
    validation_metrics: ValidationMetrics,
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

    print("\nPrior probabilities:")
    for component, probability in enumerate(validation_metrics.prior_probs):
        print(f"  Component {component:2d}: {probability:.6f}")


def save_history_json(
    path: Path,
    experiment_config: dict,
    trainer: WakeSleepTrainer,
    validation_history: list[dict],
    best_validation_wake_loss: float,
    best_epoch: int,
    best_validation_mutual_information: float,
    best_mutual_information_epoch: int,
) -> None:
    """Atomically write human-readable training and validation history."""
    if len(trainer.history) != len(validation_history):
        raise ValueError(
            "Training and validation histories have different lengths."
        )

    epoch_records = [
        {
            "training": asdict(training_metrics),
            "validation": validation_metrics,
        }
        for training_metrics, validation_metrics in zip(
            trainer.history,
            validation_history,
            strict=True,
        )
    ]

    payload = {
        "experiment_config": experiment_config,
        "completed_epochs": len(trainer.history),
        "best_epoch": best_epoch,
        "best_validation_wake_loss": best_validation_wake_loss,
        "best_validation_mutual_information": best_validation_mutual_information,
        "best_mutual_information_epoch": best_mutual_information_epoch,
        "epochs": epoch_records,
    }

    best_validation_mutual_information = -math.inf
    best_mutual_information_epoch = 0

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


def main() -> None:
    args = parse_arguments()

    seed = 42
    batch_size = 128
    validation_fraction = 0.2
    num_workers = 0

    num_components = 32
    latent_dim = 2
    learning_rate = 1e-3
    num_posterior_samples = 2

    prior_is_learnable = args.categorical_prior == "learned"

    experiment_name = (
        "mnist_ws_seed42"
        if prior_is_learnable
        else "mnist_ws_seed42_uniform_prior"
    )
    if args.mutual_information_weight > 0.0:
        weight_label = (
            f"{args.mutual_information_weight:g}".replace(".", "p")
        )
        experiment_name += f"_mi_{weight_label}"
    if args.initialization == "stage1":
        experiment_name += "_init_stage1"
    elif args.initialization == "pixel-bias":
        experiment_name += "_init_pixel_bias"
    elif args.initialization == "recognition-only":
        experiment_name += "_init_recognition_only"
    elif args.initialization == "posterior-codebook":
        experiment_name += "_init_posterior_codebook"
    elif args.initialization == "stage2-checkpoint":
        experiment_name += f"_stage3_{args.wake_codebook_estimator}"

    checkpoint_dir = Path("checkpoints") / experiment_name

    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    history_path = checkpoint_dir / "history.json"
    best_mutual_information_path = (
        checkpoint_dir / "best_mutual_information.pt"
    )

    checkpoint_files = [
        latest_path,
        best_path,
        history_path,
        latest_path.with_name(latest_path.name + ".tmp"),
        best_path.with_name(best_path.name + ".tmp"),
        history_path.with_name(history_path.name + ".tmp"),
        best_mutual_information_path,
        best_mutual_information_path.with_name(
            best_mutual_information_path.name + ".tmp"
        ),
    ]

    # ---------------------------------------------------------
    # Experiment start / resume / restart
    # ---------------------------------------------------------
    if args.resume and not latest_path.is_file():
        raise FileNotFoundError(
            f"Cannot resume: latest checkpoint not found at {latest_path}"
        )

    if args.restart:
        for path in checkpoint_files:
            if path.exists():
                path.unlink()

    elif not args.resume:
        existing_files = [path for path in checkpoint_files if path.exists()]

        if existing_files:
            raise FileExistsError(
                "An experiment already exists. Use --resume to continue "
                "or --restart to begin a new experiment."
            )

    # ---------------------------------------------------------
    # Reproducibility and data
    # ---------------------------------------------------------
    seed_everything(seed)

    data = create_mnist_dataloaders(
        MNISTConfig(
            data_dir="data",
            batch_size=batch_size,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            download=True,
        )
    )

    # ---------------------------------------------------------
    # Model and trainer
    # ---------------------------------------------------------
    model = WakeSleepModel(
        num_components=num_components,
        latent_dim=latent_dim,
        observation_dim=784,
        decoder_hidden_dims=(256, 512),
        recognition_hidden_dims=(512, 256),
        learnable_prior=prior_is_learnable
    )

    if args.initialization == "stage1":
        model.initialize_stage1(data.pixel_means)

        print("\nApplied Stage 1 initialization")
        print(
            "  Pixel mean range:          "
            f"{data.pixel_means.min().item():.4f} / "
            f"{data.pixel_means.max().item():.4f}"
        )
        print(
            "  Mean initial decoder bias: "
            f"{model.generative.decoder.network[-1].bias.mean().item():.4f}"
        )
    elif args.initialization == "pixel-bias":
        model.initialize_pixel_bias(data.pixel_means)

        print("\nApplied pixel-bias initialization")

        print(
            "  Pixel mean range:          "
            f"{data.pixel_means.min().item():.4f} / "
            f"{data.pixel_means.max().item():.4f}"
        )
        print(
            "  Mean initial decoder bias: "
            f"{model.generative.decoder.network[-1].bias.mean().item():.4f}"
        )
    elif args.initialization == "recognition-only":
        model.initialize_recognition_only()

        print("\nApplied recognition-only initialization")
        print("  Recognition head weight std: 0.01")
        print("  Decoder: unchanged")
        print("  Statistical codebook: unchanged")
        print("  Categorical prior: unchanged")
    elif args.initialization == "posterior-codebook":
        if args.resume:
            print(
                "\nResume requested: Stage 2 initialization "
                "will be restored from the experiment checkpoint."
            )
        else:
            print("\nLoading recognition warm-up checkpoint")

            initialization_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            model.to(initialization_device)

            warmup_info = load_recognition_warmup_checkpoint(
                model,
                args.codebook_warmup_checkpoint,
            )

            print("  Source checkpoint:", warmup_info["checkpoint_path"])
            print(
                "  Source best-MI epoch:",
                warmup_info["best_mutual_information_epoch"],
            )
            print(
                "  Source validation MI:",
                f"{warmup_info['best_validation_mutual_information']:.6f}",
                "nats",
            )

            print("\nCollecting recognition posterior statistics")

            statistics = collect_posterior_statistics(
                model,
                data.codebook_initialization,
            )

            masses = model.initialize_codebook_from_posterior(
                statistics.responsibilities,
                statistics.means,
                statistics.variances,
                shrinkage_strength=args.codebook_shrinkage_strength,
                variance_epsilon=1e-4,
            )

            probabilities = statistics.responsibilities.mean(dim=0)

            hard_counts = torch.bincount(
                statistics.responsibilities.argmax(dim=-1),
                minlength=num_components,
            )

            shrinkage = (
                args.codebook_shrinkage_strength
                / (masses + args.codebook_shrinkage_strength)
            )

            entropy = -(
                probabilities
                * probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()
            ).sum()

            print("\nApplied posterior-moment codebook initialization")
            print("  Observations:", statistics.num_samples)
            print("  Components:", num_components)
            print("  Aggregate perplexity:", f"{entropy.exp().item():.3f}")
            print(
                "  Hard components used:",
                int((hard_counts > 0).sum()),
                "/",
                num_components,
            )
            print(
                "  Shrinkage strength:",
                args.codebook_shrinkage_strength,
            )
            print(
                "  Components with shrinkage >= 0.5:",
                int((shrinkage >= 0.5).sum()),
            )
            print(
                "  Initialized variance min/mean/max:",
                f"{model.generative.codebook.variances.min().item():.4f} / "
                f"{model.generative.codebook.variances.mean().item():.4f} / "
                f"{model.generative.codebook.variances.max().item():.4f}",
            )
    elif args.initialization == "stage2-checkpoint":
        if args.resume:
            print(
                "\nResume requested: Stage 3 initialization "
                "will be restored from its checkpoint."
            )
        else:
            print("\nLoading Stage 2 best-MI checkpoint")

            initialization_device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            model.to(initialization_device)

            stage2_info = load_stage2_checkpoint(
                model,
                args.stage2_checkpoint,
            )

            print("  Source checkpoint:", stage2_info["checkpoint_path"])
            print(
                "  Source best-MI epoch:",
                stage2_info["best_mutual_information_epoch"],
            )
            print(
                "  Source validation MI:",
                f"{stage2_info['best_validation_mutual_information']:.6f}",
                "nats",
            )
            print("  Optimizers: initialized fresh")


    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            epochs=args.epochs,
            learning_rate=learning_rate,
            mutual_information_weight=args.mutual_information_weight,
            wake_codebook_estimator=args.wake_codebook_estimator,
            seed=seed,
            device="auto",
        ),
    )

    # These settings are checked when resuming. The total target
    # epoch count is intentionally excluded so it can be increased.
    experiment_config = {
        "dataset": "MNIST",
        "seed": seed,
        "batch_size": batch_size,
        "validation_fraction": validation_fraction,
        "num_workers": num_workers,
        "num_components": num_components,
        "latent_dim": latent_dim,
        "observation_dim": 784,
        "learning_rate": learning_rate,
        "decoder_hidden_dims": [256, 512],
        "recognition_hidden_dims": [512, 256],
        "num_posterior_samples": num_posterior_samples,
        "device": str(trainer.device),
        "categorical_prior": args.categorical_prior,
        "mutual_information_weight": args.mutual_information_weight,
        "initialization": args.initialization,
        "wake_codebook_estimator": args.wake_codebook_estimator,
    }
    if args.initialization == "posterior-codebook":
        experiment_config["codebook_initialization"] = {
            "method": "recognition_posterior_moment_matching",
            "warmup_checkpoint": str(args.codebook_warmup_checkpoint),
            "shrinkage_strength": args.codebook_shrinkage_strength,
            "variance_epsilon": 1e-4,
            "posterior_data_split": "training",
            "posterior_binarization": "fixed",
            "posterior_samples": len(data.codebook_initialization.dataset),
        }
    if args.initialization == "stage2-checkpoint":
        experiment_config["stage2_checkpoint"] = str(
            args.stage2_checkpoint
        )

    validation_history: list[dict] = []
    best_validation_wake_loss = math.inf
    best_validation_mutual_information = -math.inf
    best_mutual_information_epoch = 0
    best_epoch = 0
    start_epoch = 0

    # ---------------------------------------------------------
    # Restore checkpoint if requested
    # ---------------------------------------------------------
    if args.resume:
        print(f"Loading checkpoint: {latest_path}")

        checkpoint_info = load_checkpoint(
            latest_path,
            trainer,
            train_loader=data.train,
        )

        saved_extra_state = checkpoint_info["extra_state"]

        saved_experiment_config = dict(
            saved_extra_state.get("experiment_config", {})
        )

        # Older checkpoints predate the explicit initialization setting.
        saved_experiment_config.setdefault("initialization", "random")
        saved_experiment_config.setdefault(
            "wake_codebook_estimator",
            "sampled",
        )

        if saved_experiment_config != experiment_config:
            raise ValueError(
                "The current experiment configuration differs from the "
                "checkpoint. Restore the original configuration before resuming."
            )

        best_validation_mutual_information = float(
            saved_extra_state.get(
                "best_validation_mutual_information",
                -math.inf,
            )
        )
        best_mutual_information_epoch = int(
            saved_extra_state.get("best_mutual_information_epoch", 0)
        )
        validation_history = saved_extra_state["validation_history"]
        best_validation_wake_loss = float(
            saved_extra_state["best_validation_wake_loss"]
        )

        best_epoch = int(saved_extra_state["best_epoch"])
        start_epoch = checkpoint_info["epoch"]

        if len(validation_history) != start_epoch:
            raise ValueError(
                "Validation history length does not match the checkpoint epoch."
            )

        print(f"Resumed after epoch {start_epoch}.")

        # Recover best.pt if the process was interrupted after latest.pt
        # was written but before the corresponding best.pt was updated.
        if best_epoch == start_epoch:
            best_extra_state = {
                "experiment_config": experiment_config,
                "validation_history": validation_history,
                "best_validation_wake_loss": best_validation_wake_loss,
                "best_epoch": best_epoch,
                "best_validation_mutual_information": best_validation_mutual_information,
                "best_mutual_information_epoch": best_mutual_information_epoch,
            }

            save_checkpoint(
                best_path,
                trainer,
                train_loader=data.train,
                extra_state=best_extra_state,
            )

    # Enrich older checkpoint histories with newly introduced diagnostics.
    # This allows us to update history.json without repeating training.
    validation_history = [
        asdict(ValidationMetrics(**record))
        for record in validation_history
    ]

    if validation_history and best_mutual_information_epoch == 0:
        best_mi_index = max(
            range(len(validation_history)),
            key=lambda index: (
                validation_history[index]["mutual_information_x_k_nats"]
            ),
        )
        best_mutual_information_epoch = best_mi_index + 1
        best_validation_mutual_information = float(
            validation_history[best_mi_index][
                "mutual_information_x_k_nats"
            ]
        )

    if (
        args.resume
        and best_mutual_information_epoch == start_epoch
        and start_epoch > 0
        and not best_mutual_information_path.is_file()
    ):
        mi_extra_state = {
            "experiment_config": experiment_config,
            "validation_history": validation_history,
            "best_validation_wake_loss": best_validation_wake_loss,
            "best_epoch": best_epoch,
            "best_validation_mutual_information": (
                best_validation_mutual_information
            ),
            "best_mutual_information_epoch": (
                best_mutual_information_epoch
            ),
        }

        save_checkpoint(
            best_mutual_information_path,
            trainer,
            train_loader=data.train,
            extra_state=mi_extra_state,
        )

    if start_epoch > args.epochs:
        raise ValueError(
            f"Checkpoint already contains {start_epoch} epochs, "
            f"which exceeds the requested target of {args.epochs}."
        )

    # ---------------------------------------------------------
    # Experiment configuration
    # ---------------------------------------------------------
    print("\nDevice:", trainer.device)

    if trainer.device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(trainer.device))

    print("\nExperiment configuration")
    print("  Dataset:            MNIST")
    print(f"  Training samples:   {len(data.train.dataset)}")
    print(f"  Validation samples: {len(data.validation.dataset)}")
    print(f"  Test samples:       {len(data.test.dataset)}")
    print(f"  Batch size:         {batch_size}")
    print(f"  Batches per epoch:  {len(data.train)}")
    print(f"  Target epochs:      {args.epochs}")
    print(f"  Completed epochs:   {start_epoch}")
    print(f"  Components:         {num_components}")
    print(f"  Latent dimension:   {latent_dim}")
    print(f"  Learning rate:      {learning_rate}")
    print(f"  Random seed:        {seed}")
    print(f"  Checkpoint folder:  {checkpoint_dir}")
    print(f"  Categorical prior: {args.categorical_prior}")

    if start_epoch == args.epochs:
        print("\nRequested training target has already been reached.")

    # ---------------------------------------------------------
    # Training and validation
    # ---------------------------------------------------------
    for _ in range(start_epoch, args.epochs):
        training_metrics = trainer.fit(
            data.train,
            epochs=1,
        )[0]

        validation_metrics = evaluate_model(
            model,
            data.validation,
            device=trainer.device,
            seed=seed + 1,
            num_posterior_samples=num_posterior_samples,
        )

        check_finite_values(
            model,
            training_metrics,
            validation_metrics,
        )

        print_epoch_metrics(
            training_metrics,
            validation_metrics,
        )

        validation_history.append(asdict(validation_metrics))

        is_best = (
            validation_metrics.validation_wake_loss
            < best_validation_wake_loss
        )

        current_validation_mi = (
            validation_metrics.mutual_information_x_k_nats
        )

        if current_validation_mi is None:
            raise FloatingPointError(
                "Validation mutual information was not calculated."
            )

        is_best_mutual_information = (
            current_validation_mi > best_validation_mutual_information
        )

        if is_best_mutual_information:
            best_validation_mutual_information = current_validation_mi
            best_mutual_information_epoch = training_metrics.epoch

        if is_best:
            best_validation_wake_loss = (
                validation_metrics.validation_wake_loss
            )
            best_epoch = training_metrics.epoch

        extra_state = {
            "experiment_config": experiment_config,
            "validation_history": validation_history,
            "best_validation_wake_loss": best_validation_wake_loss,
            "best_epoch": best_epoch,
            "best_validation_mutual_information": (
                best_validation_mutual_information
            ),
            "best_mutual_information_epoch": best_mutual_information_epoch,
        }

        # Save the latest complete epoch.
        save_checkpoint(
            latest_path,
            trainer,
            train_loader=data.train,
            extra_state=extra_state,
        )

        # Save a separate checkpoint whenever validation Wake loss improves.
        if is_best:
            save_checkpoint(
                best_path,
                trainer,
                train_loader=data.train,
                extra_state=extra_state,
            )
            print(
                f"\nNew best checkpoint: epoch {best_epoch}, "
                f"validation Wake loss {best_validation_wake_loss:.6f}"
            )

        if is_best_mutual_information:
            save_checkpoint(
                best_mutual_information_path,
                trainer,
                train_loader=data.train,
                extra_state=extra_state,
            )
            print(
                "\nNew best mutual-information checkpoint: "
                f"epoch {best_mutual_information_epoch}, "
                f"validation MI "
                f"{best_validation_mutual_information:.6f} nats"
            )

        save_history_json(
            history_path,
            experiment_config,
            trainer,
            validation_history,
            best_validation_wake_loss,
            best_epoch,
            best_validation_mutual_information=(
                best_validation_mutual_information
            ),
            best_mutual_information_epoch=best_mutual_information_epoch,
        )

        print(f"\nLatest checkpoint saved: {latest_path}")

    # ---------------------------------------------------------
    # Final diagnostics and persistent summary
    # ---------------------------------------------------------
    if not validation_history:
        raise RuntimeError("No validation history is available.")

    final_validation = ValidationMetrics(**validation_history[-1])

    print_component_diagnostics(final_validation)

    codebook = model.generative.codebook

    print(f"\n{'=' * 65}")
    print("Experiment summary")
    print("  Completed epochs:", len(trainer.history))
    print("  Best epoch:", best_epoch)
    print(
        "  Best validation Wake loss:",
        f"{best_validation_wake_loss:.6f}",
    )
    print(
        "  Final validation Wake loss:",
        f"{final_validation.validation_wake_loss:.6f}",
    )
    print(
        "  Final reconstruction NLL:",
        f"{final_validation.reconstruction_nll:.6f}",
    )
    print(
        "  Final aggregate posterior perplexity:",
        f"{final_validation.aggregate_posterior_perplexity:.2f}",
    )
    print(
        "  Final hard component utilization:",
        f"{final_validation.hard_components_used}/{num_components}",
    )
    print(
        "  Codebook variance min/mean/max:",
        f"{codebook.variances.min().item():.6f} / "
        f"{codebook.variances.mean().item():.6f} / "
        f"{codebook.variances.max().item():.6f}",
    )
    print(
    "  Best validation MI epoch:",
    best_mutual_information_epoch,
    )
    print(
        "  Best validation MI:",
        f"{best_validation_mutual_information:.6f} nats",
    )

    print("\nPersistent experiment files")
    print("  Latest:", latest_path)
    print("  Best:  ", best_path)
    print("  History:", history_path)
    print("  Best mutual information:", best_mutual_information_path)

    # Persist the enriched history, including derived diagnostics.
    save_history_json(
        history_path,
        experiment_config,
        trainer,
        validation_history,
        best_validation_wake_loss,
        best_epoch,
        best_validation_mutual_information=(
            best_validation_mutual_information
        ),
        best_mutual_information_epoch=best_mutual_information_epoch,
    )


    # ---------------------------------------------------------
    # Persistent experiment plots
    # ---------------------------------------------------------
    plots_dir = history_path.parent / "plots"

    plot_paths = plot_experiment_history(history_path)

    # Load the model selected by validation Wake loss.
    best_checkpoint = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True,
    )

    best_model = WakeSleepModel(
        num_components=num_components,
        latent_dim=latent_dim,
        observation_dim=784,
        decoder_hidden_dims=(256, 512),
        recognition_hidden_dims=(512, 256),
        learnable_prior=prior_is_learnable,
    )

    best_model.load_state_dict(best_checkpoint["model_state_dict"])
    best_model.to(trainer.device)

    def save_component_digit_table(model, suffix):
        associations = evaluate_component_digit_associations(
            model,
            data.validation,
        )

        diagnostics_dir = history_path.parent / "diagnostics"
        diagnostics_dir.mkdir(parents=True, exist_ok=True)

        csv_path = diagnostics_dir / (
            f"component_digit_associations_{suffix}.csv"
        )

        num_digits = associations.counts.shape[1]
        header = (
            ["component", "assigned_count"]
            + [f"digit_{d}_count" for d in range(num_digits)]
            + [f"p_digit_{d}_given_component" for d in range(num_digits)]
        )

        with csv_path.open("w", newline="", encoding="utf-8") as file:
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
            f"  Digit associations ({suffix}): "
            f"{associations.num_samples} validation samples -> {csv_path}"
        )

    save_component_digit_table(
        best_model,
        f"best_wake_epoch_{best_epoch:02d}",
    )

    best_label = f"Best validation-Wake checkpoint, epoch {best_epoch:02d}"

    reconstruction_path = plot_reconstructions(
        best_model,
        data.validation,
        plots_dir / f"reconstructions_best_epoch_{best_epoch:02d}.png",
        num_images=8,
        seed=seed + 2,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    prior_generation_path = plot_generations(
        best_model,
        plots_dir / f"generations_prior_best_epoch_{best_epoch:02d}.png",
        num_images=32,
        columns=8,
        seed=seed + 3,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    component_generation_path = plot_component_generations(
        best_model,
        plots_dir / f"generations_componentwise_best_epoch_{best_epoch:02d}.png",
        samples_per_component=2,
        columns=8,
        seed=seed + 4,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    prior_comparison_path = plot_prior_generation_comparison(
        best_model,
        plots_dir / f"prior_generation_comparison_best_epoch_{best_epoch:02d}.png",
        num_images=16,
        columns=8,
        seed=seed + 5,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    component_mean_path = plot_component_mean_decodings(
        best_model,
        plots_dir / f"component_mean_decodings_best_epoch_{best_epoch:02d}.png",
        columns=8,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    component_probability_path = plot_component_probability_generations(
        best_model,
        plots_dir / f"component_probabilities_best_epoch_{best_epoch:02d}.png",
        samples_per_component=2,
        columns=8,
        seed=seed + 6,
        device=trainer.device,
        image_shape=(1, 28, 28),
        checkpoint_label=best_label,
    )

    if latent_dim == 2:
        codebook_path = plot_codebook_gaussians(
            best_model,
            plots_dir / f"codebook_gaussians_best_epoch_{best_epoch:02d}.png",
            device=trainer.device,
            checkpoint_label=best_label,
        )
        plot_paths["codebook_gaussians"] = codebook_path
    else:
        print(
            "\nSkipping codebook Gaussian plot: "
            f"latent dimension is {latent_dim}, but the plot requires d=2."
        )

    plot_paths["reconstructions"] = reconstruction_path
    plot_paths["prior_generations"] = prior_generation_path
    plot_paths["component_generations"] = component_generation_path
    plot_paths["prior_generation_comparison"] = prior_comparison_path
    plot_paths["component_mean_decodings"] = component_mean_path
    plot_paths["component_probability_generations"] = component_probability_path

    if best_mutual_information_path.is_file():
        mi_checkpoint = torch.load(
            best_mutual_information_path,
            map_location="cpu",
            weights_only=True,
        )

        best_model.load_state_dict(mi_checkpoint["model_state_dict"])
        best_model.to(trainer.device)
        save_component_digit_table(
            best_model,
            f"best_mi_epoch_{best_mutual_information_epoch:02d}",
        )

        mi_label = (
            "Best validation-MI checkpoint, "
            f"epoch {best_mutual_information_epoch:02d}"
        )

        mi_prior_generation_path = plot_generations(
            best_model,
            plots_dir / (
                "generations_prior_best_mi_epoch_"
                f"{best_mutual_information_epoch:02d}.png"
            ),
            num_images=32,
            columns=8,
            seed=seed + 3,
            device=trainer.device,
            image_shape=(1, 28, 28),
            checkpoint_label=mi_label,
        )

        mi_component_generation_path = plot_component_generations(
            best_model,
            plots_dir / (
                "generations_componentwise_best_mi_epoch_"
                f"{best_mutual_information_epoch:02d}.png"
            ),
            samples_per_component=2,
            columns=8,
            seed=seed + 4,
            device=trainer.device,
            image_shape=(1, 28, 28),
            checkpoint_label=mi_label,
        )

        mi_prior_comparison_path = plot_prior_generation_comparison(
            best_model,
            plots_dir / (
                "prior_generation_comparison_best_mi_epoch_"
                f"{best_mutual_information_epoch:02d}.png"
            ),
            num_images=16,
            columns=8,
            seed=seed + 5,
            device=trainer.device,
            image_shape=(1, 28, 28),
            checkpoint_label=mi_label,
        )

        plot_paths["prior_generations_best_mi"] = mi_prior_generation_path
        plot_paths["component_generations_best_mi"] = (
            mi_component_generation_path
        )
        plot_paths["prior_generation_comparison_best_mi"] = (
            mi_prior_comparison_path
        )

    print("\nExperiment plots")
    for name, path in plot_paths.items():
        print(f"  {name}: {path}")

    print("\nExperiment completed successfully.")



if __name__ == "__main__":
    main()
