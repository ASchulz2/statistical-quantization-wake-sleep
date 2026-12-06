
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _finite_number(record: dict, key: str, context: str) -> float:
    """Read and validate a finite numeric value from a history record."""
    try:
        value = float(record[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Missing or invalid '{key}' in {context}."
        ) from error

    if not math.isfinite(value):
        raise ValueError(f"'{key}' in {context} must be finite.")

    return value


def _numeric_vector(
    record: dict,
    key: str,
    context: str,
) -> list[float]:
    """Read and validate a nonempty numeric vector."""
    values = record.get(key)

    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(
            f"'{key}' in {context} must be a nonempty list."
        )

    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"'{key}' in {context} contains a nonnumeric value."
            ) from error

        if not math.isfinite(number):
            raise ValueError(
                f"'{key}' in {context} contains a non-finite value."
            )

        result.append(number)

    return result


def _load_history(history_path: str | Path) -> dict[str, Any]:
    """Load and validate the persistent experiment history."""
    path = Path(history_path)

    if not path.is_file():
        raise FileNotFoundError(f"History file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON history file: {path}") from error

    if not isinstance(payload, dict):
        raise ValueError("Experiment history must be a JSON object.")

    records = payload.get("epochs")

    if not isinstance(records, list) or not records:
        raise ValueError("Experiment history contains no epoch records.")

    component_count = None
    previous_epoch = 0

    for index, record in enumerate(records):
        context = f"epoch record {index}"

        if not isinstance(record, dict):
            raise ValueError(f"{context} must be an object.")

        training = record.get("training")
        validation = record.get("validation")

        if not isinstance(training, dict) or not isinstance(validation, dict):
            raise ValueError(
                f"{context} must contain training and validation objects."
            )

        epoch = _finite_number(training, "epoch", context)

        if not epoch.is_integer() or epoch <= previous_epoch:
            raise ValueError(
                "Epoch numbers must be positive, strictly increasing integers."
            )

        previous_epoch = int(epoch)

        for key in ("wake_loss", "sleep_loss"):
            _finite_number(training, key, context)

        for key in (
            "validation_wake_loss",
            "reconstruction_nll",
            "aggregate_posterior_perplexity",
            "prior_perplexity",
            "hard_components_used",
            "hard_component_utilization",
            "codebook_variance_min",
            "codebook_variance_mean",
            "codebook_variance_max",
        ):
            _finite_number(validation, key, context)

        aggregate = _numeric_vector(
            validation,
            "aggregate_posterior_probs",
            context,
        )
        prior = _numeric_vector(
            validation,
            "prior_probs",
            context,
        )
        counts = _numeric_vector(
            validation,
            "hard_component_counts",
            context,
        )

        if len(aggregate) != len(prior) or len(aggregate) != len(counts):
            raise ValueError(
                f"Component vector lengths differ in {context}."
            )

        if component_count is None:
            component_count = len(aggregate)
        elif len(aggregate) != component_count:
            raise ValueError(
                f"Component count changes in {context}."
            )

        if any(value < 0 for value in aggregate + prior + counts):
            raise ValueError(
                f"Component probabilities and counts must be nonnegative in {context}."
            )

        if not math.isclose(sum(aggregate), 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(
                f"Aggregate posterior probabilities do not sum to one in {context}."
            )

        if not math.isclose(sum(prior), 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(
                f"Prior probabilities do not sum to one in {context}."
            )

    return payload


def _mutual_information_from_history(validation: dict) -> float:
    """Read or derive I_q(X; K) from a validation record."""
    if "mutual_information_x_k_nats" in validation:
        return _finite_number(
            validation,
            "mutual_information_x_k_nats",
            "validation",
        )

    return max(
        0.0,
        _finite_number(
            validation,
            "aggregate_posterior_entropy_nats",
            "validation",
        )
        - _finite_number(
            validation,
            "mean_posterior_entropy_nats",
            "validation",
        ),
    )


def _aggregate_prior_kl_from_history(validation: dict) -> float:
    """Read or derive KL(q_bar(K) || p_pi(K)) from a validation record."""
    if "aggregate_posterior_prior_kl_nats" in validation:
        return _finite_number(
            validation,
            "aggregate_posterior_prior_kl_nats",
            "validation",
        )

    posterior = _numeric_vector(
        validation,
        "aggregate_posterior_probs",
        "validation",
    )
    prior = _numeric_vector(
        validation,
        "prior_probs",
        "validation",
    )

    divergence = 0.0
    for q_value, p_value in zip(posterior, prior, strict=True):
        if q_value <= 0.0:
            continue
        if p_value <= 0.0:
            raise ValueError(
                "Prior probabilities must be positive when aggregate "
                "posterior probabilities are positive."
            )

        divergence += q_value * math.log(q_value / p_value)

    return max(0.0, divergence)



def plot_experiment_history(
    history_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Create and save training and validation plots from history.json.

    Returns a dictionary mapping figure names to their output paths.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt
    import numpy as np

    history_file = Path(history_path)
    payload = _load_history(history_file)
    records = payload["epochs"]

    if output_dir is None:
        output_dir = history_file.parent / "plots"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs = [
        int(record["training"]["epoch"])
        for record in records
    ]

    training_wake = [
        float(record["training"]["wake_loss"])
        for record in records
    ]
    training_sleep = [
        float(record["training"]["sleep_loss"])
        for record in records
    ]
    training_conditional_codebook_kl = [
        float(
            record["training"].get(
                "recognition_conditional_codebook_kl",
                0.0,
            )
        )
        for record in records
    ]
    training_soft_commitment_mse = [
        float(
            record["training"].get(
                "recognition_soft_commitment_mse_per_dimension",
                0.0,
            )
        )
        for record in records
    ]
    training_categorical_prior_uniform_kl = [
        float(
            record["training"].get(
                "generative_categorical_prior_uniform_kl",
                0.0,
            )
        )
        for record in records
    ]

    training_codebook_standard_normal_kl = [
        float(
            record["training"].get(
                "generative_codebook_standard_normal_kl",
                0.0,
            )
        )
        for record in records
    ]

    validation_wake = [
        float(record["validation"]["validation_wake_loss"])
        for record in records
    ]
    reconstruction_nll = [
        float(record["validation"]["reconstruction_nll"])
        for record in records
    ]

    posterior_perplexity = [
        float(record["validation"]["aggregate_posterior_perplexity"])
        for record in records
    ]
    prior_perplexity = [
        float(record["validation"]["prior_perplexity"])
        for record in records
    ]
    mutual_information = [
        _mutual_information_from_history(record["validation"])
        for record in records
    ]

    aggregate_prior_kl = [
        _aggregate_prior_kl_from_history(record["validation"])
        for record in records
    ]
    hard_utilization = [
        float(record["validation"]["hard_components_used"])
        for record in records
    ]

    variance_min = [
        float(record["validation"]["codebook_variance_min"])
        for record in records
    ]
    variance_mean = [
        float(record["validation"]["codebook_variance_mean"])
        for record in records
    ]
    variance_max = [
        float(record["validation"]["codebook_variance_max"])
        for record in records
    ]
    variance_decomposition_fields = (
        "recognition_posterior_weighted_within_component_variance_mean",
        "recognition_posterior_weighted_between_observation_variance_mean",
        "recognition_posterior_weighted_between_component_variance_mean",
        "recognition_marginal_posterior_variance_mean",
    )

    has_variance_decomposition = all(
        all(
            record["validation"].get(field) is not None
            for field in variance_decomposition_fields
        )
        for record in records
    )

    num_components = len(
        records[-1]["validation"]["aggregate_posterior_probs"]
    )

    best_epoch = payload.get("best_epoch")

    def mark_best_epoch(axis) -> None:
        if isinstance(best_epoch, int) and best_epoch in epochs:
            axis.axvline(
                best_epoch,
                linestyle="--",
                linewidth=1.2,
                label=f"Best epoch ({best_epoch})",
            )

    def save_figure(figure, filename: str) -> Path:
        path = output_path / filename
        figure.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        return path

    output_files: dict[str, Path] = {}

    # ---------------------------------------------------------
    # 1. Training losses
    # ---------------------------------------------------------
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True,
    )

    axes[0].plot(
        epochs,
        training_wake,
        marker="o",
        label="Wake loss",
    )
    axes[0].set_ylabel("Mean negative joint log-density")
    axes[0].set_title("Wake training loss")
    axes[0].grid(True, alpha=0.3)
    mark_best_epoch(axes[0])
    axes[0].legend()

    axes[1].plot(
        epochs,
        training_sleep,
        marker="o",
        label="Sleep loss",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean negative posterior log-density")
    axes[1].set_title("Sleep training loss")
    axes[1].grid(True, alpha=0.3)
    mark_best_epoch(axes[1])
    axes[1].legend()

    figure.suptitle("Wake-Sleep training losses")
    figure.tight_layout()

    output_files["training_losses"] = save_figure(
        figure,
        "training_losses.png",
    )

    # ---------------------------------------------------------
    # 2. Recognition regularizers
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.plot(
        epochs,
        training_conditional_codebook_kl,
        marker="o",
        label="Conditional codebook KL",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("KL divergence (nats)")
    axis.set_title("Recognition conditional codebook regularization")
    axis.grid(True, alpha=0.3)
    mark_best_epoch(axis)
    axis.legend()

    figure.tight_layout()

    output_files["recognition_regularizers"] = save_figure(
        figure,
        "recognition_regularizers.png",
    )

    # ---------------------------------------------------------
    # 3. Recognition soft commitment MSE
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.plot(
        epochs,
        training_soft_commitment_mse,
        marker="o",
        label="Soft commitment MSE",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE per latent dimension")
    axis.set_title("Recognition soft commitment")
    axis.grid(True, alpha=0.3)
    mark_best_epoch(axis)
    axis.legend()

    figure.tight_layout()

    output_files["recognition_commitment_mse"] = save_figure(
        figure,
        "recognition_commitment_mse.png",
    )

    # ---------------------------------------------------------
    # Generative categorical prior regularization
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.plot(
        epochs,
        training_categorical_prior_uniform_kl,
        marker="o",
        label="KL(p_pi || Uniform)",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("KL divergence (nats)")
    axis.set_title("Generative categorical prior regularization")
    axis.grid(True, alpha=0.3)
    mark_best_epoch(axis)
    axis.legend()

    figure.tight_layout()

    # ---------------------------------------------------------
    # Generative codebook regularization
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.plot(
        epochs,
        training_codebook_standard_normal_kl,
        marker="o",
        label="KL(p_eta || N(0,I))",
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Mean component KL (nats)")
    axis.set_title("Statistical codebook regularization")
    axis.grid(True, alpha=0.3)
    mark_best_epoch(axis)
    axis.legend()

    figure.tight_layout()

    output_files["generative_codebook_standard_normal_kl"] = save_figure(
        figure,
        "generative_codebook_standard_normal_kl.png",
    )

    output_files["generative_categorical_prior_uniform_kl"] = save_figure(
        figure,
        "generative_categorical_prior_uniform_kl.png",
    )

    # ---------------------------------------------------------
    # 4. Validation metrics
    # ---------------------------------------------------------
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(9, 7),
        sharex=True,
    )

    axes[0].plot(
        epochs,
        validation_wake,
        marker="o",
        label="Validation Wake loss",
    )
    axes[0].set_ylabel("Negative joint log-density")
    axes[0].set_title("Validation Wake loss")
    axes[0].grid(True, alpha=0.3)
    mark_best_epoch(axes[0])
    axes[0].legend()

    axes[1].plot(
        epochs,
        reconstruction_nll,
        marker="o",
        label="Reconstruction NLL",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Negative observation log-likelihood")
    axes[1].set_title("Validation reconstruction NLL")
    axes[1].grid(True, alpha=0.3)
    mark_best_epoch(axes[1])
    axes[1].legend()

    figure.suptitle("Validation metrics")
    figure.tight_layout()

    output_files["validation_metrics"] = save_figure(
        figure,
        "validation_metrics.png",
    )

    
    # ---------------------------------------------------------
    # 5. Categorical and information-theoretic diagnostics
    # ---------------------------------------------------------
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(9, 10),
        sharex=True,
    )

    axes[0].plot(
        epochs,
        posterior_perplexity,
        marker="o",
        label="Aggregate posterior perplexity",
    )
    axes[0].plot(
        epochs,
        prior_perplexity,
        marker="s",
        label="Prior perplexity",
    )
    axes[0].set_ylabel("Perplexity")
    axes[0].set_ylim(bottom=0, top=num_components * 1.05)
    axes[0].set_title("Categorical perplexity")
    axes[0].grid(True, alpha=0.3)
    mark_best_epoch(axes[0])
    axes[0].legend()

    axes[1].plot(
        epochs,
        hard_utilization,
        marker="o",
        label="Hard component utilization",
    )
    axes[1].set_ylabel("Number of used components")
    axes[1].set_ylim(0, num_components + 1)
    axes[1].set_title("Hard component utilization")
    axes[1].grid(True, alpha=0.3)
    mark_best_epoch(axes[1])
    axes[1].legend()

    axes[2].plot(
        epochs,
        mutual_information,
        marker="o",
        label=r"$I_q(X;K)$",
    )
    axes[2].plot(
        epochs,
        aggregate_prior_kl,
        marker="s",
        label=r"$D_{\mathrm{KL}}(\bar q(K)\Vert p_\pi(K))$",
    )
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Nats")
    axes[2].set_title("Categorical information and prior mismatch")
    axes[2].grid(True, alpha=0.3)
    mark_best_epoch(axes[2])
    axes[2].legend()

    figure.suptitle("Categorical latent diagnostics")
    figure.tight_layout()


    output_files["categorical_diagnostics"] = save_figure(
        figure,
        "categorical_diagnostics.png",
    )

    # ---------------------------------------------------------
    # 6. Codebook variance evolution
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    axis.plot(epochs, variance_min, marker="o", label="Minimum variance")
    axis.plot(epochs, variance_mean, marker="s", label="Mean variance")
    axis.plot(epochs, variance_max, marker="^", label="Maximum variance")

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Variance")
    axis.set_title("Statistical codebook variance evolution")
    axis.grid(True, alpha=0.3)
    mark_best_epoch(axis)
    axis.legend()

    figure.tight_layout()

    output_files["codebook_variances"] = save_figure(
        figure,
        "codebook_variances.png",
    )

    # ---------------------------------------------------------
    # 7. Posterior-mass-weighted variance decomposition
    # ---------------------------------------------------------
    if has_variance_decomposition:
        variance_series = {
            "Within-component W_q": (
                "recognition_posterior_weighted_within_component_variance_mean"
            ),
            "Between-observation B_q": (
                "recognition_posterior_weighted_between_observation_variance_mean"
            ),
            "Between-component C_q": (
                "recognition_posterior_weighted_between_component_variance_mean"
            ),
            "Marginal posterior variance": (
                "recognition_marginal_posterior_variance_mean"
            ),
        }

        figure, axis = plt.subplots(figsize=(9, 6))

        for label, field in variance_series.items():
            values = [
                float(record["validation"][field])
                for record in records
            ]

            axis.plot(
                epochs,
                values,
                marker="o",
                label=label,
            )

        axis.set_xlabel("Epoch")
        axis.set_ylabel("Variance per latent dimension")
        axis.set_title("Posterior-mass-weighted latent variance decomposition")
        axis.grid(True, alpha=0.3)
        mark_best_epoch(axis)
        axis.legend()

        figure.tight_layout()

        output_files["posterior_variance_decomposition"] = save_figure(
            figure,
            "posterior_variance_decomposition.png",
        )

    # ---------------------------------------------------------
    # 8. Final component assignments and probabilities
    # ---------------------------------------------------------
    final_validation = records[-1]["validation"]

    hard_counts = final_validation["hard_component_counts"]
    aggregate_probs = final_validation["aggregate_posterior_probs"]
    prior_probs = final_validation["prior_probs"]

    components = np.arange(num_components)

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(11, 10),
        sharex=True,
    )

    axes[0].bar(components, hard_counts)
    axes[0].set_ylabel("Observations")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_title("Final hard component assignments")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(components, aggregate_probs)
    axes[1].set_ylabel("Probability")
    axes[1].set_title("Final aggregate posterior probabilities")
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(components, prior_probs)
    axes[2].set_xlabel("Component")
    axes[2].set_ylabel("Probability")
    axes[2].set_title("Final categorical prior probabilities")
    axes[2].grid(True, axis="y", alpha=0.3)

    axes[2].set_xticks(components)

    figure.suptitle(
        f"Component usage after epoch {epochs[-1]}"
    )
    figure.tight_layout()

    output_files["component_assignments"] = save_figure(
        figure,
        "component_assignments.png",
    )

    # ---------------------------------------------------------
    # 9. Component usage heatmaps across epochs
    # ---------------------------------------------------------
    posterior_matrix = np.asarray([
        record["validation"]["aggregate_posterior_probs"]
        for record in records
    ])

    prior_matrix = np.asarray([
        record["validation"]["prior_probs"]
        for record in records
    ])

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True,
    )

    posterior_image = axes[0].imshow(
        posterior_matrix,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
    )
    axes[0].set_ylabel("Epoch")
    axes[0].set_title("Aggregate posterior probability by component")
    figure.colorbar(
        posterior_image,
        ax=axes[0],
        label="Probability",
    )

    prior_image = axes[1].imshow(
        prior_matrix,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
    )
    axes[1].set_xlabel("Component")
    axes[1].set_ylabel("Epoch")
    axes[1].set_title("Categorical prior probability by component")
    figure.colorbar(
        prior_image,
        ax=axes[1],
        label="Probability",
    )

    axes[0].set_yticks(range(len(epochs)), labels=epochs)
    axes[1].set_yticks(range(len(epochs)), labels=epochs)
    axes[1].set_xticks(range(num_components))

    figure.suptitle("Evolution of categorical component usage")
    figure.tight_layout()

    output_files["component_usage_heatmaps"] = save_figure(
        figure,
        "component_usage_heatmaps.png",
    )

    return output_files

    
