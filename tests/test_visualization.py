
import json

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
