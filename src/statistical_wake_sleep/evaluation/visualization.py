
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


def _numeric_matrix(
    record: dict,
    key: str,
    context: str,
) -> list[list[float]]:
    """Read and validate a nonempty rectangular numeric matrix."""
    values = record.get(key)

    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(
            f"'{key}' in {context} must be a nonempty matrix."
        )

    result: list[list[float]] = []
    column_count = None

    for row in values:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError(
                f"'{key}' in {context} must contain nonempty rows."
            )

        numeric_row = []
        for value in row:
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

            numeric_row.append(number)

        if column_count is None:
            column_count = len(numeric_row)
        elif len(numeric_row) != column_count:
            raise ValueError(
                f"'{key}' in {context} must be rectangular."
            )

        result.append(numeric_row)

    return result


def _numeric_tensor3(
    record: dict,
    key: str,
    context: str,
) -> list[list[list[float]]]:
    """Read and validate a nonempty rectangular numeric 3D array."""
    values = record.get(key)

    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(
            f"'{key}' in {context} must be a nonempty 3D array."
        )

    result: list[list[list[float]]] = []
    component_count = None
    latent_dim = None

    for position_values in values:
        if not isinstance(position_values, (list, tuple)) or not position_values:
            raise ValueError(
                f"'{key}' in {context} must contain nonempty position slices."
            )

        numeric_components = []
        for component_values in position_values:
            if not isinstance(component_values, (list, tuple)) or not component_values:
                raise ValueError(
                    f"'{key}' in {context} must contain nonempty latent vectors."
                )

            numeric_vector = []
            for value in component_values:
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

                numeric_vector.append(number)

            if latent_dim is None:
                latent_dim = len(numeric_vector)
            elif len(numeric_vector) != latent_dim:
                raise ValueError(
                    f"'{key}' in {context} must be rectangular."
                )

            numeric_components.append(numeric_vector)

        if component_count is None:
            component_count = len(numeric_components)
        elif len(numeric_components) != component_count:
            raise ValueError(
                f"'{key}' in {context} must be rectangular."
            )

        result.append(numeric_components)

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
    position_count = None
    position_latent_dim = None
    previous_epoch = 0
    position_fields = (
        "hard_component_counts_by_position",
        "aggregate_posterior_probs_by_position",
        "prior_probs_by_position",
        "aggregate_posterior_entropy_by_position_nats",
        "mean_posterior_entropy_by_position_nats",
        "prior_entropy_by_position_nats",
        "mutual_information_by_position_nats",
        "aggregate_posterior_prior_kl_by_position_nats",
        "hard_components_used_by_position",
        "recognition_posterior_mean_vectors_by_position",
    )
    positionwise_presence = []
    variance_fields = (
        "recognition_within_component_variance_by_position_component",
        "recognition_between_observation_variance_by_position_component",
        "recognition_total_posterior_variance_by_position_component",
    )
    variance_presence = []
    for index, record in enumerate(records):
        validation = (
            record.get("validation", {})
            if isinstance(record, dict)
            else {}
        )
        if not isinstance(validation, dict):
            validation = {}
        positionwise_presence.append(
            all(field in validation for field in position_fields)
        )
        variance_field_count = sum(
            field in validation for field in variance_fields
        )
        if variance_field_count not in (0, len(variance_fields)):
            raise ValueError(
                f"Position-conditioned variance diagnostics are incomplete "
                f"in epoch record {index}."
            )
        variance_presence.append(variance_field_count == len(variance_fields))
    # Resumed histories can mix epochs written before and after a diagnostic.
    # Validate any complete variance records, but plot them only when all
    # epochs contain the complete set.
    has_complete_positionwise_fields = all(positionwise_presence)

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

        if has_complete_positionwise_fields:
            position_posterior = _numeric_matrix(
                validation,
                "aggregate_posterior_probs_by_position",
                context,
            )
            position_prior = _numeric_matrix(
                validation,
                "prior_probs_by_position",
                context,
            )
            position_counts = _numeric_matrix(
                validation,
                "hard_component_counts_by_position",
                context,
            )
            position_means = _numeric_matrix(
                validation,
                "recognition_posterior_mean_vectors_by_position",
                context,
            )
            if (
                "recognition_component_mean_vectors_by_position"
                in validation
            ):
                position_component_means = _numeric_tensor3(
                    validation,
                    "recognition_component_mean_vectors_by_position",
                    context,
                )
                if (
                    len(position_component_means) != len(position_posterior)
                    or any(
                        len(position_values) != len(position_posterior[0])
                        for position_values in position_component_means
                    )
                    or any(
                        len(component_vector) != len(position_means[0])
                        for position_values in position_component_means
                        for component_vector in position_values
                    )
                ):
                    raise ValueError(
                        "Position-resolved component-conditioned recognition "
                        f"means must have shape [position, component, "
                        f"latent_dim] consistent with the other diagnostics "
                        f"in {context}."
                    )

            if variance_presence[index]:
                position_variance_fields = (
                    "recognition_within_component_variance_by_position_component",
                    "recognition_between_observation_variance_by_position_component",
                    "recognition_total_posterior_variance_by_position_component",
                )
                position_variances = {
                    field: _numeric_tensor3(validation, field, context)
                    for field in position_variance_fields
                }
                expected_shape = (
                    len(position_posterior),
                    len(position_posterior[0]),
                    len(position_means[0]),
                )
                for field, values in position_variances.items():
                    actual_shape = (
                        len(values),
                        len(values[0]),
                        len(values[0][0]),
                    )
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"'{field}' in {context} must have shape "
                            f"{expected_shape}, received {actual_shape}."
                        )
                    if any(
                        value < 0.0
                        for position_values in values
                        for component_values in position_values
                        for value in component_values
                    ):
                        raise ValueError(
                            f"'{field}' in {context} must be nonnegative."
                        )

                within_variance = position_variances[
                    "recognition_within_component_variance_by_position_component"
                ]
                between_variance = position_variances[
                    "recognition_between_observation_variance_by_position_component"
                ]
                total_variance = position_variances[
                    "recognition_total_posterior_variance_by_position_component"
                ]
                for position in range(expected_shape[0]):
                    for component in range(expected_shape[1]):
                        for dimension in range(expected_shape[2]):
                            expected_total = (
                                within_variance[position][component][dimension]
                                + between_variance[position][component][dimension]
                            )
                            if not math.isclose(
                                total_variance[position][component][dimension],
                                expected_total,
                                rel_tol=1e-4,
                                abs_tol=1e-6,
                            ):
                                raise ValueError(
                                    "Position-conditioned total posterior "
                                    "variance must equal within-component "
                                    f"plus between-observation variance in {context}."
                                )

            matrix_shape = (
                len(position_posterior),
                len(position_posterior[0]),
            )
            if position_count is None:
                position_count = matrix_shape[0]
            elif matrix_shape[0] != position_count:
                raise ValueError(
                    f"Latent position count changes in {context}."
                )

            if (
                len(position_prior) != matrix_shape[0]
                or len(position_counts) != matrix_shape[0]
                or len(position_means) != matrix_shape[0]
                or any(
                    len(row) != matrix_shape[1]
                    for matrix in (
                        position_prior,
                        position_counts,
                    )
                    for row in matrix
                )
                or matrix_shape[1] != len(aggregate)
            ):
                raise ValueError(
                    f"Position-resolved component matrix shapes differ "
                    f"or do not match the component count in {context}."
                )

            if any(
                value < 0.0
                for matrix in (
                    position_posterior,
                    position_prior,
                    position_counts,
                )
                for row in matrix
                for value in row
            ):
                raise ValueError(
                    f"Position-resolved probabilities and counts must be "
                    f"nonnegative in {context}."
                )

            num_samples = _finite_number(
                validation,
                "num_samples",
                context,
            )
            if num_samples <= 0.0 or not num_samples.is_integer():
                raise ValueError(
                    f"num_samples in {context} must be a positive integer."
                )
            if any(
                not value.is_integer()
                for row in position_counts
                for value in row
            ):
                raise ValueError(
                    f"Position-wise hard counts must be integers in {context}."
                )

            for position in range(matrix_shape[0]):
                if not math.isclose(
                    sum(position_posterior[position]),
                    1.0,
                    rel_tol=1e-4,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        f"Position-wise posterior probabilities do not "
                        f"sum to one in {context}."
                    )
                if not math.isclose(
                    sum(position_prior[position]),
                    1.0,
                    rel_tol=1e-4,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        f"Position-wise prior probabilities do not "
                        f"sum to one in {context}."
                    )
                if not math.isclose(
                    sum(position_counts[position]),
                    num_samples,
                    rel_tol=1e-4,
                    abs_tol=1e-4,
                ):
                    raise ValueError(
                        f"Position-wise hard counts must sum to num_samples "
                        f"in {context}."
                    )

            position_vector_fields = (
                "aggregate_posterior_entropy_by_position_nats",
                "mean_posterior_entropy_by_position_nats",
                "prior_entropy_by_position_nats",
                "mutual_information_by_position_nats",
                "aggregate_posterior_prior_kl_by_position_nats",
                "hard_components_used_by_position",
            )
            for field in position_vector_fields:
                values = _numeric_vector(validation, field, context)
                if len(values) != matrix_shape[0]:
                    raise ValueError(
                        f"'{field}' in {context} must have one value "
                        "per latent position."
                    )
                if any(value < 0.0 for value in values):
                    raise ValueError(
                        f"'{field}' in {context} must be nonnegative."
                    )

            if any(
                len(row) != len(position_means[0])
                for row in position_means
            ):
                raise ValueError(
                    f"Position-wise recognition mean vectors must have "
                    f"a consistent latent dimension in {context}."
                )
            if position_latent_dim is None:
                position_latent_dim = len(position_means[0])
            elif len(position_means[0]) != position_latent_dim:
                raise ValueError(
                    f"Recognition latent dimension changes across "
                    f"positions in {context}."
                )

            hard_used = _numeric_vector(
                validation,
                "hard_components_used_by_position",
                context,
            )
            expected_hard_used = [
                float(sum(value > 0.0 for value in row))
                for row in position_counts
            ]
            if any(
                not value.is_integer()
                or value < 0.0
                or value > matrix_shape[1]
                for value in hard_used
            ) or any(
                not math.isclose(actual, expected, abs_tol=0.0)
                for actual, expected in zip(
                    hard_used,
                    expected_hard_used,
                    strict=True,
                )
            ):
                raise ValueError(
                    f"Hard component utilization by position is invalid "
                    f"in {context}."
                )

            # Position-resolved matrices must reduce to the legacy pooled
            # component statistics when averaged/summed across sites.
            pooled_posterior = [
                sum(row[component] for row in position_posterior)
                / matrix_shape[0]
                for component in range(matrix_shape[1])
            ]
            pooled_prior = [
                sum(row[component] for row in position_prior)
                / matrix_shape[0]
                for component in range(matrix_shape[1])
            ]
            pooled_counts = [
                sum(row[component] for row in position_counts)
                for component in range(matrix_shape[1])
            ]
            for name, actual_values, expected_values in (
                ("posterior", aggregate, pooled_posterior),
                ("prior", prior, pooled_prior),
                ("hard counts", counts, pooled_counts),
            ):
                if any(
                    not math.isclose(
                        actual,
                        expected,
                        rel_tol=1e-4,
                        abs_tol=1e-4,
                    )
                    for actual, expected in zip(
                        actual_values,
                        expected_values,
                        strict=True,
                    )
                ):
                    raise ValueError(
                        f"Position-resolved {name} do not reproduce the "
                        f"pooled values in {context}."
                    )

            aggregate_entropy_values = _numeric_vector(
                validation,
                "aggregate_posterior_entropy_by_position_nats",
                context,
            )
            conditional_entropy_values = _numeric_vector(
                validation,
                "mean_posterior_entropy_by_position_nats",
                context,
            )
            prior_entropy_values = _numeric_vector(
                validation,
                "prior_entropy_by_position_nats",
                context,
            )
            mutual_information_values = _numeric_vector(
                validation,
                "mutual_information_by_position_nats",
                context,
            )
            prior_kl_values = _numeric_vector(
                validation,
                "aggregate_posterior_prior_kl_by_position_nats",
                context,
            )

            def entropy(probabilities: list[float]) -> float:
                return -sum(
                    probability * math.log(probability)
                    for probability in probabilities
                    if probability > 0.0
                )

            for position in range(matrix_shape[0]):
                expected_aggregate_entropy = entropy(
                    position_posterior[position]
                )
                expected_prior_entropy = entropy(position_prior[position])
                expected_mutual_information = max(
                    0.0,
                    expected_aggregate_entropy
                    - conditional_entropy_values[position],
                )
                expected_prior_kl = 0.0
                for q_value, p_value in zip(
                    position_posterior[position],
                    position_prior[position],
                    strict=True,
                ):
                    if q_value <= 0.0:
                        continue
                    if p_value <= 0.0:
                        raise ValueError(
                            f"Position-wise prior probability must be "
                            f"positive wherever posterior mass is positive "
                            f"in {context}."
                        )
                    expected_prior_kl += (
                        q_value * math.log(q_value / p_value)
                    )
                for name, actual, expected in (
                    (
                        "aggregate posterior entropy",
                        aggregate_entropy_values[position],
                        expected_aggregate_entropy,
                    ),
                    (
                        "prior entropy",
                        prior_entropy_values[position],
                        expected_prior_entropy,
                    ),
                    (
                        "marginal mutual information",
                        mutual_information_values[position],
                        expected_mutual_information,
                    ),
                    (
                        "posterior-to-prior marginal KL",
                        prior_kl_values[position],
                        max(0.0, expected_prior_kl),
                    ),
                ):
                    if not math.isclose(
                        actual,
                        expected,
                        rel_tol=1e-4,
                        abs_tol=1e-4,
                    ):
                        raise ValueError(
                            f"Position-wise {name} is inconsistent "
                            f"with its distribution in {context}."
                        )

    return payload


def _mutual_information_from_history(validation: dict) -> float:
    """Read or derive global or position-wise categorical information."""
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
    """Read or derive the aggregate or position-wise prior mismatch metric."""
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




def plot_recognition_component_means(
    component_mean_vectors: list[list[float]] | tuple[tuple[float, ...], ...],
    global_mean_vector: list[float] | tuple[float, ...],
    aggregate_posterior_probs: list[float] | tuple[float, ...],
    output_path: str | Path,
    *,
    checkpoint_label: str,
) -> Path:
    """Plot two-dimensional recognition component means and posterior masses."""
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    component_means = np.asarray(component_mean_vectors, dtype=np.float64)
    global_mean = np.asarray(global_mean_vector, dtype=np.float64)
    component_probs = np.asarray(aggregate_posterior_probs, dtype=np.float64)

    if (
        component_means.ndim != 2
        or component_means.shape[0] == 0
        or component_means.shape[1] != 2
    ):
        raise ValueError(
            "Recognition component means must have shape (num_components, 2)."
        )

    num_components = component_means.shape[0]

    if global_mean.shape != (2,):
        raise ValueError("Recognition global mean must have shape (2,).")

    if component_probs.shape != (num_components,):
        raise ValueError(
            "Recognition component means and aggregate probabilities "
            "have inconsistent component counts."
        )

    if not all(
        np.isfinite(values).all()
        for values in (component_means, global_mean, component_probs)
    ):
        raise ValueError(
            "Recognition component-mean diagnostics must contain "
            "only finite values."
        )

    if np.any(component_probs < 0.0) or not np.isclose(
        component_probs.sum(),
        1.0,
        atol=1e-4,
    ):
        raise ValueError("Aggregate posterior probabilities are invalid.")

    between_component_contribution = (
        component_probs
        * ((component_means - global_mean[None, :]) ** 2).mean(axis=1)
    )

    # Label both high-mass components and geometrically influential
    # low-mass components.
    label_count = min(5, num_components)
    selected_components = set(
        np.argsort(component_probs)[-label_count:].tolist()
    )
    selected_components.update(
        np.argsort(between_component_contribution)[-label_count:].tolist()
    )

    coordinates = np.concatenate(
        (component_means, global_mean[None, :]),
        axis=0,
    )
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    padding = 0.08 * np.maximum(upper - lower, 1.0)

    figure, axis = plt.subplots(figsize=(8, 7))

    points = axis.scatter(
        component_means[:, 0],
        component_means[:, 1],
        s=35.0 + 1100.0 * component_probs,
        alpha=0.78,
        edgecolors="black",
        linewidths=0.55,
        zorder=2,
    )

    axis.scatter(
        global_mean[0],
        global_mean[1],
        marker="*",
        s=230,
        color="black",
        edgecolors="white",
        linewidths=0.8,
        label="Global posterior mean",
        zorder=5,
    )

    for rank, component in enumerate(sorted(selected_components)):
        offset = (5, 5) if rank % 2 == 0 else (-8, -8)
        axis.annotate(
            str(component),
            component_means[component],
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            zorder=6,
        )

    axis.set_xlabel("Recognition mean, dimension 1")
    axis.set_ylabel("Recognition mean, dimension 2")
    axis.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
    axis.set_ylim(lower[1] - padding[1], upper[1] + padding[1])
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.25)

    reference_masses = np.unique(
        np.round(
            np.quantile(component_probs, [0.25, 0.50, 0.75, 1.0]),
            6,
        )
    )
    point_color = points.get_facecolors()[0]
    legend_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markerfacecolor=point_color,
            markeredgecolor="black",
            markersize=np.sqrt(35.0 + 1100.0 * mass),
            label=f"{mass:.1%}",
        )
        for mass in reference_masses
    ]
    legend_handles.append(
        Line2D(
            [],
            [],
            marker="*",
            linestyle="None",
            markerfacecolor="black",
            markeredgecolor="white",
            markersize=12,
            label="Global mean",
        )
    )
    axis.legend(
        handles=legend_handles,
        title=r"Aggregate posterior mass $\bar q(k)$",
        fontsize=8,
    )

    figure.suptitle(
        f"Recognition component-mean geometry — {checkpoint_label}\n"
        "Marker area represents aggregate posterior mass"
    )
    figure.tight_layout()

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(path, dpi=160, bbox_inches="tight")
    finally:
        plt.close(figure)

    return path


def _spatial_grid_shape_from_history(
    experiment_config: dict,
    validation: dict,
) -> tuple[int, int] | None:
    """Resolve spatial grid geometry when position-wise diagnostics exist."""
    configured_grid = experiment_config.get("spatial_grid_shape")
    if configured_grid is not None:
        if (
            not isinstance(configured_grid, (list, tuple))
            or len(configured_grid) != 2
            or any(
                isinstance(size, bool)
                or not isinstance(size, int)
                or size <= 0
                for size in configured_grid
            )
        ):
            raise ValueError(
                "experiment_config.spatial_grid_shape must contain two "
                "positive integers."
            )
        return int(configured_grid[0]), int(configured_grid[1])

    image_shape = experiment_config.get("image_shape")
    if (
        isinstance(image_shape, (list, tuple))
        and len(image_shape) == 3
        and all(
            isinstance(size, int) and not isinstance(size, bool) and size > 0
            for size in image_shape
        )
    ):
        height, width = image_shape[1:]
        if height % 4 == 0 and width % 4 == 0:
            return height // 4, width // 4

    num_positions = experiment_config.get("num_latent_positions")
    if num_positions is None:
        for field in (
            "aggregate_posterior_probs_by_position",
            "hard_component_counts_by_position",
            "recognition_posterior_mean_vectors_by_position",
            "recognition_component_mean_vectors_by_position",
        ):
            position_values = validation.get(field)
            if isinstance(position_values, (list, tuple)):
                num_positions = len(position_values)
                break

    # Legacy histories may label a run as spatial without storing any of
    # the position-resolved metrics. Their non-spatial history figures remain
    # valid, and no grid geometry is needed when all spatial plots are skipped.
    if num_positions is None:
        return None

    if (
        isinstance(num_positions, bool)
        or not isinstance(num_positions, int)
        or num_positions <= 0
    ):
        raise ValueError(
            "Spatial history metadata must identify a positive number of "
            "latent positions or the convolutional image shape."
        )

    grid_side = math.isqrt(num_positions)
    if grid_side * grid_side != num_positions:
        raise ValueError(
            "Non-square spatial histories must store spatial_grid_shape "
            "or a convolutional image_shape."
        )

    return grid_side, grid_side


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
    experiment_config = payload.get("experiment_config", {})
    if not isinstance(experiment_config, dict):
        experiment_config = {}
    categorical_prior = experiment_config.get("categorical_prior", "learned")
    codebook_structure = experiment_config.get("codebook_structure", "global")
    is_pixelcnn = categorical_prior == "pixelcnn"
    is_spatial = codebook_structure == "spatial"
    spatial_grid_shape = (
        _spatial_grid_shape_from_history(
            experiment_config,
            records[-1]["validation"],
        )
        if is_spatial
        else None
    )
    num_positions = (
        spatial_grid_shape[0] * spatial_grid_shape[1]
        if spatial_grid_shape is not None
        else 0
    )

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
    validation_categorical_prior_nll = [
        float(record["validation"].get("categorical_prior_nll", 0.0))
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
    # Categorical-prior fit or factorized-prior regularization
    # ---------------------------------------------------------
    figure, axis = plt.subplots(figsize=(9, 5))

    if is_pixelcnn:
        axis.plot(
            epochs,
            validation_categorical_prior_nll,
            marker="o",
            label="Validation joint prior NLL",
        )
        axis.set_ylabel("Negative log probability (nats/map)")
        axis.set_title("Autoregressive PixelCNN prior fit")
    else:
        axis.plot(
            epochs,
            training_categorical_prior_uniform_kl,
            marker="o",
            label="KL(p_pi || Uniform)",
        )
        axis.set_ylabel("KL divergence (nats)")
        axis.set_title("Generative categorical prior regularization")

    axis.set_xlabel("Epoch")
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

    if is_pixelcnn:
        output_files["categorical_prior_nll"] = save_figure(
            figure,
            "categorical_prior_nll.png",
        )
    else:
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
    prior_perplexity_label = (
        "Geometric mean prior marginal perplexity"
        if is_pixelcnn
        else "Prior perplexity"
    )
    axes[0].plot(
        epochs,
        prior_perplexity,
        marker="s",
        label=prior_perplexity_label,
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

    mutual_information_label = (
        "Sum of position-wise marginal MI"
        if is_spatial
        else r"$I_q(X;K)$"
    )
    prior_divergence_label = (
        "Sum of position-wise marginal KL"
        if is_spatial
        else r"$D_{\mathrm{KL}}(\bar q(K)\Vert p_\pi(K))$"
    )
    axes[2].plot(
        epochs,
        mutual_information,
        marker="o",
        label=mutual_information_label,
    )
    axes[2].plot(
        epochs,
        aggregate_prior_kl,
        marker="s",
        label=prior_divergence_label,
    )
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Nats")
    axes[2].set_title(
        "Position-wise information and marginal prior mismatch"
        if is_spatial
        else "Categorical information and prior mismatch"
    )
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
    axes[2].set_title(
        "Pooled PixelCNN prior marginals"
        if is_pixelcnn
        else "Final categorical prior probabilities"
    )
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
    axes[1].set_title(
        "Pooled PixelCNN prior marginals by component"
        if is_pixelcnn
        else "Categorical prior probability by component"
    )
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

    # ---------------------------------------------------------
    # 10. Position-resolved categorical diagnostics
    # ---------------------------------------------------------
    positionwise_fields = (
        "hard_component_counts_by_position",
        "aggregate_posterior_probs_by_position",
        "prior_probs_by_position",
        "aggregate_posterior_entropy_by_position_nats",
        "mean_posterior_entropy_by_position_nats",
        "prior_entropy_by_position_nats",
        "mutual_information_by_position_nats",
        "aggregate_posterior_prior_kl_by_position_nats",
        "hard_components_used_by_position",
        "recognition_posterior_mean_vectors_by_position",
    )
    has_positionwise_diagnostics = is_spatial and all(
        all(
            field in record["validation"]
            for field in positionwise_fields
        )
        for record in records
    )
    position_variance_fields = (
        "recognition_within_component_variance_by_position_component",
        "recognition_between_observation_variance_by_position_component",
        "recognition_total_posterior_variance_by_position_component",
    )
    has_position_conditioned_variances = is_spatial and all(
        all(
            field in record["validation"]
            for field in position_variance_fields
        )
        for record in records
    )

    if has_positionwise_diagnostics:
        final_positionwise = records[-1]["validation"]
        posterior_by_position = np.asarray(
            final_positionwise["aggregate_posterior_probs_by_position"],
            dtype=np.float64,
        )
        prior_by_position = np.asarray(
            final_positionwise["prior_probs_by_position"],
            dtype=np.float64,
        )
        hard_counts_by_position = np.asarray(
            final_positionwise["hard_component_counts_by_position"],
            dtype=np.float64,
        )

        expected_shape = (num_positions, num_components)
        if (
            posterior_by_position.shape != expected_shape
            or prior_by_position.shape != expected_shape
            or hard_counts_by_position.shape != expected_shape
        ):
            raise ValueError(
                "Spatial position-resolved component diagnostics must "
                f"have shape {expected_shape}."
            )

        hard_frequencies_by_position = (
            hard_counts_by_position
            / hard_counts_by_position.sum(axis=1, keepdims=True)
        )
        grid_height, grid_width = spatial_grid_shape
        position_labels = [
            f"({position // grid_width},{position % grid_width})"
            for position in range(num_positions)
        ]

        figure, axes = plt.subplots(
            3,
            1,
            figsize=(13, 14),
            sharex=True,
        )
        usage_matrices = (
            (
                posterior_by_position,
                "Aggregate posterior marginal q-bar(k at position)",
            ),
            (
                prior_by_position,
                (
                    "Estimated PixelCNN prior marginal p(k at position)"
                    if is_pixelcnn
                    else "Categorical prior marginal p(k at position)"
                ),
            ),
            (
                hard_frequencies_by_position,
                "Hard assignment frequency by position",
            ),
        )

        for axis, (matrix, title) in zip(
            axes,
            usage_matrices,
            strict=True,
        ):
            image = axis.imshow(
                matrix,
                aspect="auto",
                interpolation="nearest",
                origin="upper",
            )
            axis.set_ylabel("Position (row, column)")
            axis.set_title(title)
            axis.set_yticks(
                range(num_positions),
                labels=position_labels,
                fontsize=6,
            )
            figure.colorbar(
                image,
                ax=axis,
                label="Probability / frequency",
            )

        axes[-1].set_xlabel("Component")
        axes[-1].set_xticks(range(num_components))
        figure.suptitle(
            f"Position-resolved component usage after epoch {epochs[-1]}"
        )
        figure.tight_layout()

        output_files["spatial_position_component_usage"] = save_figure(
            figure,
            "spatial_position_component_usage.png",
        )

        position_maps = (
            (
                np.asarray(
                    final_positionwise[
                        "aggregate_posterior_entropy_by_position_nats"
                    ],
                    dtype=np.float64,
                ),
                "Aggregate posterior entropy",
            ),
            (
                np.asarray(
                    final_positionwise[
                        "mean_posterior_entropy_by_position_nats"
                    ],
                    dtype=np.float64,
                ),
                "Mean conditional posterior entropy",
            ),
            (
                np.asarray(
                    final_positionwise[
                        "mutual_information_by_position_nats"
                    ],
                    dtype=np.float64,
                ),
                "Marginal mutual information",
            ),
            (
                np.asarray(
                    final_positionwise[
                        "aggregate_posterior_prior_kl_by_position_nats"
                    ],
                    dtype=np.float64,
                ),
                "Posterior-to-prior marginal KL",
            ),
            (
                np.asarray(
                    final_positionwise["prior_entropy_by_position_nats"],
                    dtype=np.float64,
                ),
                (
                    "Estimated prior marginal entropy"
                    if is_pixelcnn
                    else "Prior marginal entropy"
                ),
            ),
            (
                np.asarray(
                    final_positionwise["hard_components_used_by_position"],
                    dtype=np.float64,
                ),
                "Hard components used",
            ),
        )

        figure, axes = plt.subplots(2, 3, figsize=(13, 8))
        for axis, (values, title) in zip(
            axes.flat,
            position_maps,
            strict=True,
        ):
            if values.shape != (num_positions,):
                raise ValueError(
                    f"{title} must contain one value per spatial position."
                )
            image = axis.imshow(
                values.reshape(spatial_grid_shape),
                interpolation="nearest",
                origin="upper",
            )
            axis.set_title(title)
            axis.set_xlabel("Grid column")
            axis.set_ylabel("Grid row")
            axis.set_xticks(range(grid_width))
            axis.set_yticks(range(grid_height))
            figure.colorbar(image, ax=axis, shrink=0.82)

        figure.suptitle(
            f"Position-wise categorical information after epoch {epochs[-1]}"
        )
        figure.tight_layout()
        output_files["spatial_position_information_maps"] = save_figure(
            figure,
            "spatial_position_information_maps.png",
        )

        position_mi_history = np.asarray(
            [
                record["validation"]["mutual_information_by_position_nats"]
                for record in records
            ],
            dtype=np.float64,
        )
        position_kl_history = np.asarray(
            [
                record["validation"][
                    "aggregate_posterior_prior_kl_by_position_nats"
                ]
                for record in records
            ],
            dtype=np.float64,
        )

        figure, axes = plt.subplots(
            2,
            1,
            figsize=(13, 8),
            sharex=True,
        )
        epoch_tick_indices = np.unique(
            np.linspace(
                0,
                len(epochs) - 1,
                num=min(len(epochs), 10),
                dtype=int,
            )
        )
        for axis, matrix, title in (
            (
                axes[0],
                position_mi_history,
                "Marginal mutual information by position",
            ),
            (
                axes[1],
                position_kl_history,
                "Posterior-to-prior marginal KL by position",
            ),
        ):
            image = axis.imshow(
                matrix,
                aspect="auto",
                interpolation="nearest",
                origin="lower",
            )
            axis.set_ylabel("Epoch")
            axis.set_title(title)
            axis.set_yticks(
                epoch_tick_indices,
                labels=[epochs[index] for index in epoch_tick_indices],
            )
            figure.colorbar(image, ax=axis, label="Nats")

        axes[-1].set_xlabel("Position (row-major raster order)")
        axes[-1].set_xticks(
            range(num_positions),
            labels=position_labels,
            rotation=90,
            fontsize=6,
        )
        figure.suptitle("Evolution of position-wise information diagnostics")
        figure.tight_layout()
        output_files["spatial_position_information_history"] = save_figure(
            figure,
            "spatial_position_information_history.png",
        )


    # ---------------------------------------------------------
    # Recognition component-mean geometry at the best-Wake epoch
    # ---------------------------------------------------------
    best_wake_record = next(
        (
            record
            for record in records
            if isinstance(best_epoch, int)
            and not isinstance(best_epoch, bool)
            and int(record["training"]["epoch"]) == best_epoch
        ),
        records[-1],
    )
    mean_validation = best_wake_record["validation"]
    selected_epoch = int(best_wake_record["training"]["epoch"])
    raw_component_means = mean_validation.get(
        "recognition_component_mean_vectors"
    )
    raw_global_mean = mean_validation.get(
        "recognition_global_mean_vector"
    )

    # Older histories may not contain recognition mean vectors. Keep them
    # usable and add the plot only when the diagnostics are available.
    if raw_component_means and raw_global_mean:
        component_means = np.asarray(raw_component_means, dtype=np.float64)
        global_mean = np.asarray(raw_global_mean, dtype=np.float64)

        if (
            component_means.ndim != 2
            or component_means.shape[0] != num_components
            or component_means.shape[1] == 0
        ):
            raise ValueError(
                "Recognition component means must have shape "
                "(num_components, latent_dim)."
            )

        if global_mean.shape != (component_means.shape[1],):
            raise ValueError(
                "Recognition global mean must match the component-mean "
                "latent dimension."
            )

        if component_means.shape[1] == 2:
            output_files["recognition_component_means"] = (
                plot_recognition_component_means(
                    raw_component_means,
                    raw_global_mean,
                    mean_validation["aggregate_posterior_probs"],
                    output_path / "recognition_component_means.png",
                    checkpoint_label=(
                        "best validation-Wake checkpoint, "
                        f"epoch {selected_epoch}"
                    ),
                )
            )

    # Position-specific component-conditioned means retain a separate
    # recognition mean for every site/component pair. Their weighted
    # aggregation over components is the posterior-expected mean map below.
    raw_position_component_means = mean_validation.get(
        "recognition_component_mean_vectors_by_position"
    )
    if is_spatial and raw_position_component_means is not None:
        position_component_means = np.asarray(
            raw_position_component_means,
            dtype=np.float64,
        )
        if (
            position_component_means.ndim != 3
            or position_component_means.shape[0] != num_positions
            or position_component_means.shape[1] != num_components
            or position_component_means.shape[2] == 0
        ):
            raise ValueError(
                "Spatial component-conditioned recognition means must "
                "have shape (num_positions, num_components, latent_dim)."
            )
        if not np.isfinite(position_component_means).all():
            raise ValueError(
                "Spatial component-conditioned recognition means must be finite."
            )

        if position_component_means.shape[2] == 2:
            grid_width = spatial_grid_shape[1]
            position_labels = [
                f"({position // grid_width},{position % grid_width})"
                for position in range(num_positions)
            ]
            figure, axes = plt.subplots(
                2,
                1,
                figsize=(14, 9),
                sharex=True,
            )
            for dimension, axis in enumerate(axes):
                matrix = position_component_means[:, :, dimension]
                color_limit = max(
                    float(np.abs(matrix).max()),
                    np.finfo(np.float64).eps,
                )
                image = axis.imshow(
                    matrix,
                    aspect="auto",
                    interpolation="nearest",
                    origin="upper",
                    cmap="coolwarm",
                    vmin=-color_limit,
                    vmax=color_limit,
                )
                axis.set_ylabel("Position (row, column)")
                axis.set_title(
                    "Component-conditioned recognition mean, "
                    f"latent dimension {dimension + 1}"
                )
                axis.set_yticks(
                    range(num_positions),
                    labels=position_labels,
                    fontsize=5,
                )
                figure.colorbar(
                    image,
                    ax=axis,
                    label=f"Latent mean (dimension {dimension + 1})",
                )

            axes[-1].set_xlabel("Component")
            axes[-1].set_xticks(
                range(num_components),
                labels=range(num_components),
                fontsize=6,
            )
            figure.suptitle(
                "Position-specific component-conditioned recognition means — "
                f"best validation-Wake epoch {selected_epoch}"
            )
            figure.tight_layout()
            output_files["spatial_component_conditioned_recognition_means"] = (
                save_figure(
                    figure,
                    "spatial_component_conditioned_recognition_means.png",
                )
            )

    # ---------------------------------------------------------
    # Component-conditioned recognition variance decomposition
    # ---------------------------------------------------------
    if has_position_conditioned_variances:
        variance_validation = mean_validation
        variance_matrices = (
            (
                "recognition_within_component_variance_by_position_component",
                "Within-component conditional variance",
            ),
            (
                "recognition_between_observation_variance_by_position_component",
                "Between-observation variance of recognition means",
            ),
            (
                "recognition_total_posterior_variance_by_position_component",
                "Total posterior variance",
            ),
        )
        variance_arrays = {
            field: np.asarray(
                variance_validation[field],
                dtype=np.float64,
            )
            for field, _ in variance_matrices
        }
        expected_shape = (num_positions, num_components)
        if any(
            values.ndim != 3
            or values.shape[:2] != expected_shape
            for values in variance_arrays.values()
        ):
            raise ValueError(
                "Spatial component-conditioned recognition variances must "
                "have shape (num_positions, num_components, latent_dim)."
            )

        latent_dim = next(iter(variance_arrays.values())).shape[2]
        if all(values.shape[2] == latent_dim for values in variance_arrays.values()):
            if latent_dim == 2:
                grid_width = spatial_grid_shape[1]
                position_labels = [
                    f"({position // grid_width},{position % grid_width})"
                    for position in range(num_positions)
                ]
                figure, axes = plt.subplots(
                    len(variance_matrices),
                    latent_dim,
                    figsize=(14, 15),
                    sharex=True,
                    sharey=True,
                )
                for row, (field, title) in enumerate(variance_matrices):
                    values = variance_arrays[field]
                    for dimension in range(latent_dim):
                        axis = axes[row, dimension]
                        image = axis.imshow(
                            values[:, :, dimension],
                            aspect="auto",
                            interpolation="nearest",
                            origin="upper",
                        )
                        axis.set_title(
                            f"{title}, latent dimension {dimension + 1}"
                        )
                        axis.set_ylabel("Position (row, column)")
                        axis.set_yticks(
                            range(num_positions),
                            labels=position_labels,
                            fontsize=5,
                        )
                        figure.colorbar(
                            image,
                            ax=axis,
                            shrink=0.82,
                            label="Variance",
                        )

                for axis in axes[-1, :]:
                    axis.set_xlabel("Component")
                    axis.set_xticks(
                        range(num_components),
                        labels=range(num_components),
                        fontsize=6,
                    )
                figure.suptitle(
                    "Position- and component-conditioned recognition "
                    "variance decomposition — "
                    f"best validation-Wake epoch {selected_epoch}"
                )
                figure.tight_layout()
                output_files[
                    "spatial_component_conditioned_recognition_variances"
                ] = save_figure(
                    figure,
                    "spatial_component_conditioned_recognition_variances.png",
                )

    # Position-specific posterior means show the average recognition latent
    # location at each grid site. This is a shared-codebook diagnostic: the
    # recognition network may produce different means at different positions.
    raw_position_means = mean_validation.get(
        "recognition_posterior_mean_vectors_by_position"
    )
    if is_spatial and raw_position_means:
        position_means = np.asarray(
            raw_position_means,
            dtype=np.float64,
        )
        if (
            position_means.ndim != 2
            or position_means.shape[0] != num_positions
        ):
            raise ValueError(
                "Spatial recognition posterior means must have "
                "num_positions rows."
            )
        if not np.isfinite(position_means).all():
            raise ValueError(
                "Spatial recognition posterior means must be finite."
            )

        if position_means.shape[1] == 2:
            figure, axes = plt.subplots(1, 2, figsize=(10, 4))
            for dimension, axis in enumerate(axes):
                image = axis.imshow(
                    position_means[:, dimension].reshape(spatial_grid_shape),
                    interpolation="nearest",
                    origin="upper",
                )
                axis.set_title(
                    "Posterior-expected recognition latent mean, "
                    f"dimension {dimension + 1}"
                )
                axis.set_xlabel("Grid column")
                axis.set_ylabel("Grid row")
                axis.set_xticks(range(spatial_grid_shape[1]))
                axis.set_yticks(range(spatial_grid_shape[0]))
                figure.colorbar(image, ax=axis, shrink=0.82)

            figure.suptitle(
                "Position-specific posterior-expected recognition means — "
                f"best validation-Wake epoch {selected_epoch}"
            )
            figure.tight_layout()
            output_files["spatial_recognition_posterior_mean_maps"] = (
                save_figure(
                    figure,
                    "spatial_recognition_posterior_mean_maps.png",
                )
            )

    return output_files

    
