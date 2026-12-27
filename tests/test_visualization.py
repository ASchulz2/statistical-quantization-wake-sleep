
import json
import math

import pytest

from statistical_wake_sleep.evaluation import plot_experiment_history


def make_history():
    epochs = []

    for epoch in range(1, 3):
        epochs.append(
            {
                "training": {
                    "epoch": epoch,
                    "wake_loss": 200.0 - 5.0 * epoch,
                    "sleep_loss": 5.0 - 0.5 * epoch,
                    "mutual_information": 0.2 * epoch,
                    "recognition_conditional_codebook_kl": 0.1 * epoch,
                    "generative_categorical_prior_uniform_kl": 0.03 * epoch,
                    "generative_codebook_standard_normal_kl": 0.04 * epoch,
                    "num_samples": 100,
                    "num_batches": 2,
                },
                "validation": {
                    "num_samples": 20,
                    "num_batches": 1,
                    "posterior_samples_per_observation": 2,
                    "validation_wake_loss": 195.0 - 3.0 * epoch,
                    "reconstruction_nll": 190.0 - 2.0 * epoch,
                    "mean_posterior_entropy_nats": 1.0,
                    "aggregate_posterior_entropy_nats": 1.0,
                    "aggregate_posterior_perplexity": 2.7,
                    "hard_components_used": 2,
                    "hard_component_utilization": 2.0 / 3.0,
                    "hard_component_counts": [15, 5, 0],
                    "aggregate_posterior_probs": [0.6, 0.3, 0.1],
                    "prior_entropy_nats": 1.0,
                    "prior_perplexity": 2.7,
                    "prior_probs": [0.4, 0.4, 0.2],
                    "codebook_variance_min": 0.8 + 0.1 * epoch,
                    "codebook_variance_mean": 1.0 + 0.1 * epoch,
                    "codebook_variance_max": 1.2 + 0.1 * epoch,
                },
            }
        )

    return {
        "experiment_config": {"dataset": "test"},
        "completed_epochs": 2,
        "best_epoch": 1,
        "best_validation_wake_loss": 192.0,
        "epochs": epochs,
    }


def make_spatial_history(
    *,
    num_components=49,
    num_positions=49,
    image_shape=None,
):
    history = make_history()
    history["experiment_config"].update(
        {
            "codebook_structure": "spatial",
            "categorical_prior": "pixelcnn",
            "num_latent_positions": num_positions,
        }
    )

    if image_shape is not None:
        history["experiment_config"]["image_shape"] = image_shape

    num_samples = 20

    for epoch, record in enumerate(history["epochs"], start=1):
        validation = record["validation"]

        posterior_by_position = []
        prior_by_position = []
        hard_counts_by_position = []
        aggregate_entropy_by_position = []
        mean_entropy_by_position = []
        prior_entropy_by_position = []
        mutual_information_by_position = []
        prior_kl_by_position = []
        hard_used_by_position = []
        recognition_means_by_position = []
        recognition_component_means_by_position = []
        within_variance_by_position = []
        between_variance_by_position = []
        total_variance_by_position = []

        for position in range(num_positions):
            posterior_weights = [
                1.0 + ((component + position + epoch) % 7)
                for component in range(num_components)
            ]
            posterior_total = sum(posterior_weights)
            posterior_by_position.append(
                [value / posterior_total for value in posterior_weights]
            )

            prior_weights = [
                2.0 if component == position else 1.0
                for component in range(num_components)
            ]
            prior_total = sum(prior_weights)
            prior_by_position.append(
                [value / prior_total for value in prior_weights]
            )

            hard_counts = [0] * num_components
            hard_counts[position] = num_samples
            hard_counts_by_position.append(hard_counts)

            aggregate_entropy = -sum(
                probability * math.log(probability)
                for probability in posterior_by_position[-1]
                if probability > 0.0
            )
            mean_entropy = 0.7 + 0.001 * position
            aggregate_entropy_by_position.append(aggregate_entropy)
            mean_entropy_by_position.append(mean_entropy)
            prior_entropy_by_position.append(
                -sum(
                    probability * math.log(probability)
                    for probability in prior_by_position[-1]
                    if probability > 0.0
                )
            )
            mutual_information_by_position.append(
                max(0.0, aggregate_entropy - mean_entropy)
            )
            prior_kl_by_position.append(
                sum(
                    q_value * math.log(q_value / p_value)
                    for q_value, p_value in zip(
                        posterior_by_position[-1],
                        prior_by_position[-1],
                        strict=True,
                    )
                    if q_value > 0.0
                )
            )
            hard_used_by_position.append(1)
            recognition_means_by_position.append(
                [position / num_positions, -position / num_positions]
            )
            recognition_component_means_by_position.append(
                [
                    [
                        position / num_positions + component / 100.0,
                        -position / num_positions - component / 100.0,
                    ]
                    for component in range(num_components)
                ]
            )

            within_variance_by_position.append(
                [
                    [
                        0.2 + position / 100.0 + component / 1000.0,
                        0.3 + position / 100.0 + component / 1000.0,
                    ]
                    for component in range(num_components)
                ]
            )
            between_variance_by_position.append(
                [
                    [
                        0.1 + position / 200.0 + component / 2000.0,
                        0.15 + position / 200.0 + component / 2000.0,
                    ]
                    for component in range(num_components)
                ]
            )
            total_variance_by_position.append(
                [
                    [
                        within_variance_by_position[-1][component][dimension]
                        + between_variance_by_position[-1][component][dimension]
                        for dimension in range(2)
                    ]
                    for component in range(num_components)
                ]
            )

        aggregate_probs = [
            sum(row[component] for row in posterior_by_position)
            / num_positions
            for component in range(num_components)
        ]
        prior_probs = [
            sum(row[component] for row in prior_by_position)
            / num_positions
            for component in range(num_components)
        ]
        mean_aggregate_entropy = (
            sum(aggregate_entropy_by_position) / num_positions
        )
        mean_conditional_entropy = (
            sum(mean_entropy_by_position) / num_positions
        )
        mean_prior_entropy = (
            sum(prior_entropy_by_position) / num_positions
        )
        total_mutual_information = sum(mutual_information_by_position)
        total_prior_kl = sum(prior_kl_by_position)

        validation.update(
            num_samples=num_samples,
            hard_components_used=num_components,
            hard_component_utilization=1.0,
            hard_component_counts=[num_samples] * num_components,
            aggregate_posterior_probs=aggregate_probs,
            prior_probs=prior_probs,
            aggregate_posterior_entropy_nats=mean_aggregate_entropy,
            aggregate_posterior_perplexity=math.exp(mean_aggregate_entropy),
            mean_posterior_entropy_nats=mean_conditional_entropy,
            mutual_information_x_k_nats=total_mutual_information,
            aggregate_posterior_prior_kl_nats=total_prior_kl,
            prior_entropy_nats=mean_prior_entropy,
            prior_perplexity=math.exp(mean_prior_entropy),
            hard_component_counts_by_position=hard_counts_by_position,
            aggregate_posterior_probs_by_position=posterior_by_position,
            prior_probs_by_position=prior_by_position,
            aggregate_posterior_entropy_by_position_nats=(
                aggregate_entropy_by_position
            ),
            mean_posterior_entropy_by_position_nats=mean_entropy_by_position,
            prior_entropy_by_position_nats=prior_entropy_by_position,
            mutual_information_by_position_nats=(
                mutual_information_by_position
            ),
            aggregate_posterior_prior_kl_by_position_nats=(
                prior_kl_by_position
            ),
            hard_components_used_by_position=hard_used_by_position,
            recognition_posterior_mean_vectors_by_position=(
                recognition_means_by_position
            ),
            recognition_component_mean_vectors_by_position=(
                recognition_component_means_by_position
            ),
            recognition_within_component_variance_by_position_component=(
                within_variance_by_position
            ),
            recognition_between_observation_variance_by_position_component=(
                between_variance_by_position
            ),
            recognition_total_posterior_variance_by_position_component=(
                total_variance_by_position
            ),
        )

    return history


def make_history_with_variance_decomposition():
    history = make_history()

    for epoch, record in enumerate(history["epochs"], start=1):
        validation = record["validation"]

        within = 0.5 * epoch
        between_observations = 1.0 * epoch
        between_components = 0.25 * epoch
        conditional = within + between_observations
        marginal = conditional + between_components

        validation.update(
            recognition_posterior_weighted_within_component_variance_mean=(
                within
            ),
            recognition_posterior_weighted_between_observation_variance_mean=(
                between_observations
            ),
            recognition_posterior_weighted_between_component_variance_mean=(
                between_components
            ),
            recognition_posterior_weighted_conditional_variance_mean=(
                conditional
            ),
            recognition_marginal_posterior_variance_mean=marginal,
        )

    return history


def test_plot_experiment_history_creates_all_figures(tmp_path):
    history_path = tmp_path / "history.json"

    history_path.write_text(
        json.dumps(make_history()),
        encoding="utf-8",
    )

    output_dir = tmp_path / "plots"

    paths = plot_experiment_history(
        history_path,
        output_dir,
    )

    expected_names = {
        "training_losses",
        "validation_metrics",
        "categorical_diagnostics",
        "codebook_variances",
        "component_assignments",
        "component_usage_heatmaps",
        "recognition_regularizers",
        "recognition_commitment_mse",
        "generative_categorical_prior_uniform_kl",
        "generative_codebook_standard_normal_kl",
    }

    assert set(paths) == expected_names

    for path in paths.values():
        assert path.is_file()
        assert path.stat().st_size > 0
        assert path.suffix == ".png"


def test_spatial_history_creates_position_resolved_diagnostic_figures(
    tmp_path,
):
    history_path = tmp_path / "spatial_history.json"
    history_path.write_text(
        json.dumps(make_spatial_history()),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    expected_names = {
        "spatial_position_component_usage",
        "spatial_position_information_maps",
        "spatial_position_information_history",
        "spatial_recognition_posterior_mean_maps",
        "spatial_component_conditioned_recognition_means",
        "spatial_component_conditioned_recognition_variances",
    }
    assert expected_names.issubset(paths)

    for name in expected_names:
        assert paths[name].is_file()
        assert paths[name].stat().st_size > 0


def test_spatial_history_rejects_non_rectangular_position_matrices(tmp_path):
    history = make_spatial_history()
    history["epochs"][1]["validation"]["prior_probs_by_position"][3].pop()

    history_path = tmp_path / "invalid_spatial_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(ValueError, match="must be rectangular"):
        plot_experiment_history(history_path)


def test_spatial_history_rejects_pooled_marginal_inconsistency(tmp_path):
    history = make_spatial_history()
    history["epochs"][1]["validation"]["aggregate_posterior_probs"][0] += 0.01
    history["epochs"][1]["validation"]["aggregate_posterior_probs"][1] -= 0.01

    history_path = tmp_path / "inconsistent_spatial_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="do not reproduce the pooled values",
    ):
        plot_experiment_history(history_path)


def test_spatial_history_rejects_non_rectangular_component_conditioned_means(
    tmp_path,
):
    history = make_spatial_history()
    history["epochs"][1]["validation"][
        "recognition_component_mean_vectors_by_position"
    ][3][7].pop()

    history_path = tmp_path / "invalid_component_conditioned_means.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(ValueError, match="must be rectangular"):
        plot_experiment_history(history_path)


def test_spatial_history_without_component_conditioned_means_remains_compatible(
    tmp_path,
):
    history = make_spatial_history()
    for record in history["epochs"]:
        record["validation"].pop(
            "recognition_component_mean_vectors_by_position"
        )

    history_path = tmp_path / "legacy_component_means_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    paths = plot_experiment_history(history_path)

    assert "spatial_position_component_usage" in paths
    assert "spatial_position_information_maps" in paths
    assert "spatial_position_information_history" in paths
    assert "spatial_recognition_posterior_mean_maps" in paths
    assert "spatial_component_conditioned_recognition_means" not in paths


def test_spatial_history_rejects_non_rectangular_component_conditioned_variances(
    tmp_path,
):
    history = make_spatial_history()
    history["epochs"][1]["validation"][
        "recognition_within_component_variance_by_position_component"
    ][3][7].pop()

    history_path = tmp_path / "invalid_component_conditioned_variances.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(ValueError, match="must be rectangular"):
        plot_experiment_history(history_path)


def test_spatial_history_rejects_inconsistent_total_conditioned_variance(
    tmp_path,
):
    history = make_spatial_history()
    history["epochs"][1]["validation"][
        "recognition_total_posterior_variance_by_position_component"
    ][3][7][0] += 0.2

    history_path = tmp_path / "inconsistent_component_variance.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="total posterior variance must equal",
    ):
        plot_experiment_history(history_path)


def test_spatial_history_rejects_partial_conditioned_variance_fields(
    tmp_path,
):
    history = make_spatial_history()
    history["epochs"][1]["validation"].pop(
        "recognition_total_posterior_variance_by_position_component"
    )

    history_path = tmp_path / "partial_component_variance.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(ValueError, match="variance diagnostics are incomplete"):
        plot_experiment_history(history_path)


def test_spatial_history_without_component_conditioned_variances_remains_compatible(
    tmp_path,
):
    history = make_spatial_history()
    variance_fields = (
        "recognition_within_component_variance_by_position_component",
        "recognition_between_observation_variance_by_position_component",
        "recognition_total_posterior_variance_by_position_component",
    )
    for record in history["epochs"]:
        for field in variance_fields:
            record["validation"].pop(field)

    history_path = tmp_path / "legacy_component_variance_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    paths = plot_experiment_history(history_path)

    assert "spatial_component_conditioned_recognition_means" in paths
    assert "spatial_component_conditioned_recognition_variances" not in paths


def test_spatial_history_rejects_non_integer_hard_counts(tmp_path):
    history = make_spatial_history()
    history["epochs"][0]["validation"][
        "hard_component_counts_by_position"
    ][0][0] = 19.5
    history["epochs"][0]["validation"][
        "hard_component_counts_by_position"
    ][0][1] = 0.5

    history_path = tmp_path / "fractional_spatial_counts.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    with pytest.raises(ValueError, match="must be integers"):
        plot_experiment_history(history_path)


def test_mixed_legacy_spatial_history_skips_position_history_plots(
    tmp_path,
):
    history = make_spatial_history()
    history["epochs"][0]["validation"].pop(
        "mutual_information_by_position_nats"
    )

    history_path = tmp_path / "partial_spatial_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    paths = plot_experiment_history(history_path)

    assert "spatial_position_component_usage" not in paths
    assert "spatial_position_information_maps" not in paths
    assert "spatial_position_information_history" not in paths


def test_plot_experiment_history_defaults_to_plots_directory(tmp_path):
    history_path = tmp_path / "history.json"

    history_path.write_text(
        json.dumps(make_history()),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert all(path.parent.name == "plots" for path in paths.values())


def test_plot_experiment_history_rejects_empty_history(tmp_path):
    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps({"epochs": []}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no epoch records"):
        plot_experiment_history(history_path)


def test_plot_experiment_history_rejects_inconsistent_components(tmp_path):
    history = make_history()
    history["epochs"][1]["validation"]["prior_probs"] = [0.5, 0.5]

    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(history),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Component vector lengths differ"):
        plot_experiment_history(history_path)


def test_plot_experiment_history_rejects_invalid_probabilities(tmp_path):
    history = make_history()
    history["epochs"][0]["validation"]["prior_probs"] = [0.2, 0.2, 0.2]

    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(history),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="do not sum to one"):
        plot_experiment_history(history_path)


def test_plot_experiment_history_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="History file not found"):
        plot_experiment_history(tmp_path / "missing.json")

def test_plot_experiment_history_creates_variance_decomposition_plot(
    tmp_path,
):
    history_path = tmp_path / "history.json"

    history_path.write_text(
        json.dumps(make_history_with_variance_decomposition()),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert "posterior_variance_decomposition" in paths

    plot_path = paths["posterior_variance_decomposition"]
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0

def test_plot_experiment_history_creates_recognition_regularizer_plot(
    tmp_path,
):
    history_path = tmp_path / "history.json"

    history_path.write_text(
        json.dumps(make_history()),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert "recognition_regularizers" in paths

    plot_path = paths["recognition_regularizers"]
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0

def test_plot_experiment_history_accepts_legacy_history_without_codebook_kl(
    tmp_path,
):
    history = make_history()

    for record in history["epochs"]:
        record["training"].pop(
            "recognition_conditional_codebook_kl",
        )
        record["training"].pop(
            "generative_categorical_prior_uniform_kl",
        )
        record["training"].pop(
            "generative_codebook_standard_normal_kl",
        )

    history_path = tmp_path / "legacy_history.json"
    history_path.write_text(
        json.dumps(history),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert "recognition_regularizers" in paths
    assert paths["recognition_regularizers"].is_file()
    assert paths["recognition_regularizers"].stat().st_size > 0


def test_plot_experiment_history_creates_recognition_component_mean_plot(
    tmp_path,
):
    history = make_history()
    for epoch, record in enumerate(history["epochs"], start=1):
        record["validation"].update(
            recognition_component_mean_vectors=[
                [-1.0 - 0.1 * epoch, 0.0],
                [1.0 + 0.1 * epoch, 0.5],
                [0.0, 1.0 + 0.1 * epoch],
            ],
            recognition_global_mean_vector=[0.0, 0.4],
        )

    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(history),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert "recognition_component_means" in paths
    plot_path = paths["recognition_component_means"]
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0


def test_plot_experiment_history_skips_component_mean_plot_for_higher_latent_dim(
    tmp_path,
):
    history = make_history()
    for record in history["epochs"]:
        record["validation"].update(
            recognition_component_mean_vectors=[
                [-1.0, 0.0, 0.5],
                [1.0, 0.5, -0.5],
                [0.0, 1.0, 0.0],
            ],
            recognition_global_mean_vector=[0.0, 0.4, 0.0],
        )

    history_path = tmp_path / "history.json"
    history_path.write_text(
        json.dumps(history),
        encoding="utf-8",
    )

    paths = plot_experiment_history(history_path)

    assert "recognition_component_means" not in paths



def test_pixelcnn_history_plots_joint_prior_nll_not_uniform_kl(tmp_path):
    history = make_history()
    history["experiment_config"].update(
        {
            "categorical_prior": "pixelcnn",
            "codebook_structure": "spatial",
        }
    )
    for epoch, record in enumerate(history["epochs"], start=1):
        record["validation"]["categorical_prior_nll"] = 40.0 - epoch

    history_path = tmp_path / "pixelcnn_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    paths = plot_experiment_history(history_path)

    assert "categorical_prior_nll" in paths
    assert "generative_categorical_prior_uniform_kl" not in paths
    assert paths["categorical_prior_nll"].is_file()


def test_cifar10_spatial_history_creates_8x8_position_diagnostics(tmp_path):
    history = make_spatial_history(
        num_components=64,
        num_positions=64,
        image_shape=[3, 32, 32],
    )
    history_path = tmp_path / "cifar10_spatial_history.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")

    paths = plot_experiment_history(history_path)

    expected_names = {
        "spatial_position_component_usage",
        "spatial_position_information_maps",
        "spatial_position_information_history",
        "spatial_recognition_posterior_mean_maps",
        "spatial_component_conditioned_recognition_means",
        "spatial_component_conditioned_recognition_variances",
    }
    assert expected_names.issubset(paths)

    for name in expected_names:
        assert paths[name].is_file()
        assert paths[name].stat().st_size > 0
