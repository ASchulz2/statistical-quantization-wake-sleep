
"""Tests for experiment reporting helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from statistical_wake_sleep.evaluation import (
    ComponentDigitAssociations,
    ValidationMetrics,
)
from statistical_wake_sleep.experiment.config import ExperimentSettings
from statistical_wake_sleep.experiment.reporting import (
    check_finite_values,
    print_component_diagnostics,
    print_epoch_metrics,
    print_model_specifications,
    print_runtime_summary,
    save_component_digit_table,
    save_history_json,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)
from statistical_wake_sleep.training import EpochMetrics


def make_training_metrics() -> EpochMetrics:
    return EpochMetrics(
        epoch=1,
        wake_loss=10.0,
        sleep_loss=5.0,
        num_samples=128,
        num_batches=1,
        mutual_information=0.5,
        recognition_conditional_codebook_kl=0.37,
        generative_categorical_prior_uniform_kl=0.16,
        generative_codebook_standard_normal_kl=0.27,
    )


def make_validation_metrics() -> ValidationMetrics:
    return ValidationMetrics(
        num_samples=128,
        num_batches=1,
        posterior_samples_per_observation=2,
        validation_wake_loss=11.0,
        reconstruction_nll=8.0,
        mean_posterior_entropy_nats=0.5,
        aggregate_posterior_entropy_nats=0.7,
        aggregate_posterior_perplexity=2.0,
        hard_components_used=2,
        hard_component_utilization=1.0,
        hard_component_counts=(64, 64),
        aggregate_posterior_probs=(0.5, 0.5),
        prior_entropy_nats=0.69,
        prior_perplexity=2.0,
        prior_probs=(0.5, 0.5),
        codebook_variance_min=0.1,
        codebook_variance_mean=1.0,
        codebook_variance_max=2.0,
        mutual_information_x_k_nats=0.2,
        aggregate_posterior_prior_kl_nats=0.01,
        recognition_soft_commitment_mse_per_dimension=0.15,
        recognition_posterior_weighted_within_component_variance_mean=0.2,
        recognition_posterior_weighted_between_observation_variance_mean=0.5,
        recognition_posterior_weighted_between_component_variance_mean=0.3,
        recognition_posterior_weighted_conditional_variance_mean=0.7,
        recognition_marginal_posterior_variance_mean=1.0,
        recognition_component_mean_vectors=((0.0, 0.0), (1.0, 1.0)),
        recognition_global_mean_vector=(0.5, 0.5),
    )


def make_associations() -> ComponentDigitAssociations:
    return ComponentDigitAssociations(
        counts=torch.tensor([[3, 1], [1, 3]]),
        digit_given_component=torch.tensor(
            [[0.75, 0.25], [0.25, 0.75]]
        ),
        component_given_digit=torch.tensor(
            [[0.75, 0.25], [0.25, 0.75]]
        ),
        component_counts=torch.tensor([4, 4]),
        digit_counts=torch.tensor([4, 4]),
    )


def test_check_finite_values_accepts_finite_model_and_metrics() -> None:
    model = nn.Linear(2, 2)

    check_finite_values(
        model,
        make_training_metrics(),
        make_validation_metrics(),
    )


def test_check_finite_values_rejects_non_finite_metric() -> None:
    model = nn.Linear(2, 2)
    training_metrics = make_training_metrics()
    training_metrics = EpochMetrics(
        epoch=training_metrics.epoch,
        wake_loss=float("nan"),
        sleep_loss=training_metrics.sleep_loss,
        num_samples=training_metrics.num_samples,
        num_batches=training_metrics.num_batches,
        mutual_information=training_metrics.mutual_information,
    )

    with pytest.raises(
        FloatingPointError,
        match="Training Wake loss is not finite",
    ):
        check_finite_values(
            model,
            training_metrics,
            make_validation_metrics(),
        )


def test_check_finite_values_rejects_non_finite_parameter() -> None:
    model = nn.Linear(2, 2)

    with torch.no_grad():
        model.weight[0, 0] = float("nan")

    with pytest.raises(
        FloatingPointError,
        match="Model parameter 'weight' contains non-finite values",
    ):
        check_finite_values(
            model,
            make_training_metrics(),
            make_validation_metrics(),
        )


def test_save_history_json_preserves_expected_schema(tmp_path) -> None:
    training_metrics = replace(
        make_training_metrics(),
        generative_objective=12.0,
        recognition_objective=8.0,
        sleep_moment_matching_loss=0.3,
        sleep_moment_matching_mean_mse=0.1,
        sleep_moment_matching_variance_mse=0.2,
    )
    validation_history = [
        {
            "validation_wake_loss": 11.0,
            "reconstruction_nll": 8.0,
        }
    ]
    trainer = SimpleNamespace(history=[training_metrics])
    output_path = tmp_path / "history.json"

    save_history_json(
        path=output_path,
        experiment_config={"seed": 42, "num_components": 2},
        trainer=trainer,
        validation_history=validation_history,
        best_validation_wake_loss=11.0,
        best_epoch=1,
        best_validation_mutual_information=0.2,
        best_mutual_information_epoch=1,
        best_validation_soft_commitment_mse_per_dimension=0.15,
        best_soft_commitment_epoch=1,
        best_validation_reconstruction_nll=8.0,
        best_reconstruction_nll_epoch=1,
        epoch_runtime_seconds=[12.5],
    )

    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["experiment_config"] == {
        "seed": 42,
        "num_components": 2,
    }
    assert (
        payload["epochs"][0]["training"][
            "recognition_conditional_codebook_kl"
        ]
        == 0.37
    )
    assert (
        payload["epochs"][0]["training"][
            "generative_categorical_prior_uniform_kl"
        ]
        == 0.16
    )
    assert (
        payload["epochs"][0]["training"][
            "generative_codebook_standard_normal_kl"
        ]
        == 0.27
    )
    assert payload["epochs"][0]["training"]["generative_objective"] == 12.0
    assert payload["epochs"][0]["training"]["recognition_objective"] == 8.0
    assert payload["epochs"][0]["training"]["sleep_moment_matching_loss"] == 0.3
    assert (
        payload["epochs"][0]["training"]["sleep_moment_matching_mean_mse"]
        == 0.1
    )
    assert (
        payload["epochs"][0]["training"]["sleep_moment_matching_variance_mse"]
        == 0.2
    )
    assert payload["completed_epochs"] == 1
    assert payload["best_epoch"] == 1
    assert payload["best_validation_wake_loss"] == 11.0
    assert payload["best_validation_mutual_information"] == 0.2
    assert payload["best_mutual_information_epoch"] == 1
    assert (
        payload["best_validation_soft_commitment_mse_per_dimension"]
        == 0.15
    )
    assert payload["best_soft_commitment_epoch"] == 1
    assert payload["best_validation_reconstruction_nll"] == 8.0
    assert payload["best_reconstruction_nll_epoch"] == 1
    assert payload["epochs"][0]["training"]["epoch"] == 1
    assert payload["epochs"][0]["validation"] == validation_history[0]
    assert payload["epochs"][0]["runtime_seconds"] == 12.5
    assert payload["runtime_summary"]["total_training_validation_seconds"] == 12.5
    assert payload["runtime_summary"]["mean_epoch_seconds"] == 12.5
    assert payload["runtime_summary"]["measured_epochs"] == 1
    assert payload["runtime_summary"]["unmeasured_epochs"] == 0
    assert not output_path.with_name(output_path.name + ".tmp").exists()


def test_save_history_json_rejects_mismatched_history_lengths(
    tmp_path,
) -> None:
    trainer = SimpleNamespace(history=[make_training_metrics()])

    with pytest.raises(
        ValueError,
        match="Training and validation histories have different lengths",
    ):
        save_history_json(
            path=tmp_path / "history.json",
            experiment_config={},
            trainer=trainer,
            validation_history=[],
            best_validation_wake_loss=11.0,
            best_epoch=1,
            best_validation_mutual_information=0.2,
            best_mutual_information_epoch=1,
            best_validation_soft_commitment_mse_per_dimension=0.15,
            best_soft_commitment_epoch=1,
            best_validation_reconstruction_nll=8.0,
            best_reconstruction_nll_epoch=1,
        )


def test_save_component_digit_table_writes_expected_csv(tmp_path) -> None:
    associations = make_associations()
    output_path = tmp_path / "diagnostics" / "associations.csv"

    save_component_digit_table(
        associations=associations,
        path=output_path,
        suffix="best_wake",
    )

    with output_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(csv.reader(file))

    assert rows[0] == [
        "component",
        "assigned_count",
        "digit_0_count",
        "digit_1_count",
        "p_digit_0_given_component",
        "p_digit_1_given_component",
    ]
    assert rows[1] == ["0", "4", "3", "1", "0.75", "0.25"]
    assert rows[2] == ["1", "4", "1", "3", "0.25", "0.75"]


def test_print_model_specifications_reports_rgb_pixelcnn_architecture(
    capsys,
) -> None:
    settings = ExperimentSettings(
        dataset="CIFAR10",
        prior_hidden_channels=4,
        prior_layers=1,
        decoder_num_mixtures=2,
        recognition_conv_layers=3,
        decoder_conv_layers=2,
    )
    model = WakeSleepModel(
        num_components=settings.num_components,
        latent_dim=settings.latent_dim,
        observation_dim=settings.observation_dim,
        decoder_hidden_dims=settings.decoder_hidden_dims,
        recognition_hidden_dims=settings.recognition_hidden_dims,
        recognition_architecture=settings.recognition_architecture,
        decoder_architecture=settings.decoder_architecture,
        codebook_structure=settings.codebook_structure,
        categorical_prior="pixelcnn",
        prior_hidden_channels=settings.prior_hidden_channels,
        prior_layers=settings.prior_layers,
        image_shape=settings.image_shape,
        observation_model=settings.observation_model,
        decoder_num_mixtures=settings.decoder_num_mixtures,
        recognition_conv_layers=settings.recognition_conv_layers,
        decoder_conv_layers=settings.decoder_conv_layers,
        recognition_activation=settings.recognition_activation,
        decoder_activation=settings.decoder_activation,
    )

    print_model_specifications(model, settings)

    output = capsys.readouterr().out

    assert "Observation: 3 x 32 x 32 (D=3072)" in output
    assert "Spatial layout: 8 x 8 (64 positions, row-major)" in output
    assert "Encoder: Conv2d 3->32->64" in output
    assert "3 convolutional layers total" in output
    assert "feature map 64 x 8 x 8" in output
    assert "2 hidden convolutional blocks" in output
    assert "row-major PixelCNN; 4 hidden channels, 1 masked residual block with SiLU" in output
    assert "discretized mixture of logistics; 2 mixtures/pixel" in output
    assert "20 output parameter channels" in output
    assert "Recognition total:" in output
    assert "Generative total:" in output
    expected_total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert f"Model total:               {expected_total_parameters:,}" in output


def test_print_epoch_metrics_includes_key_sections(capsys) -> None:
    print_epoch_metrics(
        make_training_metrics(),
        make_validation_metrics(),
        epoch_runtime_seconds=65.25,
    )

    output = capsys.readouterr().out

    assert "Epoch 1" in output
    assert "Runtime (training + validation): 00:01:05.25" in output
    assert "Training" in output
    assert "Validation" in output
    assert "Categorical posterior" in output
    assert "Statistical codebook" in output
    assert "Mutual information I_q(X;K)" in output
    assert "Soft commitment MSE/dim: 0.150000" in output
    assert "Training soft commitment MSE/dim:" in output
    assert "Posterior-mass-weighted variance decomposition" in output
    assert "Between-component C_q" in output
    assert "Marginal posterior total" in output


def test_print_epoch_metrics_uses_rgb_spatial_pixel_count(capsys) -> None:
    print_epoch_metrics(
        make_training_metrics(),
        make_validation_metrics(),
        num_pixels=1024,
    )

    output = capsys.readouterr().out

    assert "Reconstruction NLL/pixel: 0.007812" in output


def test_print_runtime_summary_reports_total_mean_and_untimed_epochs(
    capsys,
) -> None:
    print_runtime_summary([60.2, 120.4, None])

    output = capsys.readouterr().out

    assert "Runtime (training + validation)" in output
    assert "Total measured time:        00:03:00.60" in output
    assert "Mean epoch time:            00:01:30.30" in output
    assert "Timed epochs:               2/3" in output
    assert "Older epochs without timing: 1" in output


def test_print_runtime_summary_handles_no_timing_data(capsys) -> None:
    print_runtime_summary([None, None])

    output = capsys.readouterr().out

    assert "Timing data:                unavailable" in output


def test_check_finite_values_rejects_missing_validation_soft_commitment():
    model = nn.Linear(2, 2)
    validation_metrics = replace(
        make_validation_metrics(),
        recognition_soft_commitment_mse_per_dimension=None,
    )

    with pytest.raises(
        FloatingPointError,
        match="Validation soft commitment MSE per dimension is unavailable",
    ):
        check_finite_values(
            model,
            make_training_metrics(),
            validation_metrics,
        )


def test_print_epoch_metrics_labels_spatial_soft_commitment_as_position_sum(
    capsys,
) -> None:
    print_epoch_metrics(
        make_training_metrics(),
        make_validation_metrics(),
        codebook_structure="spatial",
    )

    output = capsys.readouterr().out

    assert (
        "Sum position-wise soft commitment MSE/dim: 0.150000"
        in output
    )


def test_print_component_diagnostics_includes_all_components(
    capsys,
) -> None:
    print_component_diagnostics(make_validation_metrics())

    output = capsys.readouterr().out

    assert "Final component assignment diagnostics" in output
    assert "Component  0" in output
    assert "Component  1" in output
    assert "Aggregate posterior probabilities" in output
    assert "Prior probabilities" in output

def test_check_finite_values_rejects_nonfinite_conditional_codebook_kl():
    model = nn.Linear(2, 2)

    training_metrics = replace(
        make_training_metrics(),
        recognition_conditional_codebook_kl=float("nan"),
    )

    with pytest.raises(
        FloatingPointError,
        match="Training conditional codebook KL is not finite",
    ):
        check_finite_values(
            model,
            training_metrics,
            make_validation_metrics(),
        )

@pytest.mark.parametrize(
    ("field", "message"),
    [
        (
            "generative_categorical_prior_uniform_kl",
            "Training categorical prior KL to uniform is not finite",
        ),
        (
            "generative_codebook_standard_normal_kl",
            "Training codebook KL to standard normal is not finite",
        ),
        (
            "wake_shared_latent_prior_nll",
            "Training shared-latent prior NLL is not finite",
        ),
        (
            "sleep_shared_gaussian_posterior_nll",
            "Training shared Gaussian posterior NLL is not finite",
        ),
    ],
)
def test_check_finite_values_rejects_nonfinite_generative_regularizers(
    field,
    message,
):
    model = nn.Linear(2, 2)

    training_metrics = replace(
        make_training_metrics(),
        **{field: float("nan")},
    )

    with pytest.raises(FloatingPointError, match=message):
        check_finite_values(
            model,
            training_metrics,
            make_validation_metrics(),
        )


def test_save_component_digit_table_supports_class_labels(tmp_path) -> None:
    associations = make_associations()
    output_path = tmp_path / "diagnostics" / "class_associations.csv"

    save_component_digit_table(
        associations=associations,
        path=output_path,
        suffix="best_wake",
        label_name="class",
    )

    with output_path.open("r", encoding="utf-8") as file:
        header = file.readline().strip().split(",")

    assert header[:4] == [
        "component",
        "assigned_count",
        "class_0_count",
        "class_1_count",
    ]


def test_print_epoch_metrics_reports_used_objectives_and_weighted_terms(
    capsys,
) -> None:
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=2.0,
            categorical_prior_nll=0.5,
            codebook_nll=0.25,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=1.5,
            conditional_gaussian_posterior_nll=0.75,
            moment_matching=0.2,
            moment_matching_variance_weight=3.0,
        ),
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.4,
            categorical_prior_kl=0.1,
        ),
    )
    training_metrics = replace(
        make_training_metrics(),
        generative_objective=12.0,
        recognition_objective=8.0,
        wake_decoder_nll=1.0,
        wake_categorical_prior_nll=2.0,
        wake_codebook_nll=4.0,
        sleep_categorical_posterior_nll=2.0,
        sleep_conditional_gaussian_posterior_nll=4.0,
        sleep_moment_matching_mean_mse=3.0,
        sleep_moment_matching_variance_mse=5.0,
        mutual_information=0.5,
        recognition_categorical_prior_kl=0.75,
    )

    print_epoch_metrics(
        training_metrics,
        make_validation_metrics(),
        objective_config=objective_config,
    )
    output = capsys.readouterr().out

    assert "Generative objective:      12.000000" in output
    assert "Recognition objective:    8.000000" in output
    assert "Sleep moment mean MSE" in output
    assert "raw=    3.000000" in output
    assert "contribution=    0.600000" in output
    assert "Mutual-information reward" in output
    assert "contribution=   -0.200000" in output


def test_print_objective_configuration_includes_all_sleep_weights(capsys):
    from statistical_wake_sleep.experiment.reporting import (
        print_objective_configuration,
    )

    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(shared_latent_prior_nll=0.3),
        sleep=SleepLossWeights(
            shared_gaussian_posterior_nll=0.4,
            moment_matching=0.15,
            moment_matching_variance_weight=2.5,
        ),
    )
    print_objective_configuration(
        objective_config,
        shared_latent_enabled=True,
    )
    output = capsys.readouterr().out

    assert "Shared-latent prior NLL:            0.3" in output
    assert "Shared Gaussian posterior NLL:     0.4" in output
    assert "Aggregate moment matching:         0.15" in output
    assert "Moment variance coefficient:       2.5" in output


def test_print_epoch_metrics_reports_shared_latent_terms_and_normalized_gaussian_nll(
    capsys,
) -> None:
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=1.2,
            categorical_prior_nll=0.8,
            codebook_nll=0.5,
            shared_latent_prior_nll=0.25,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=1.1,
            conditional_gaussian_posterior_nll=0.9,
            shared_gaussian_posterior_nll=0.4,
            moment_matching=0.3,
            moment_matching_variance_weight=2.0,
        ),
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.6,
            categorical_prior_kl=0.7,
            conditional_codebook_kl=0.2,
            commitment_mse=0.15,
            standard_normal_kl=0.1,
        ),
    )
    training_metrics = replace(
        make_training_metrics(),
        wake_loss=8.05,
        sleep_loss=24.8,
        generative_objective=8.05,
        recognition_objective=32.8,
        wake_decoder_nll=2.0,
        wake_categorical_prior_nll=3.0,
        wake_codebook_nll=4.0,
        wake_shared_latent_prior_nll=5.0,
        sleep_categorical_posterior_nll=6.0,
        sleep_conditional_gaussian_posterior_nll=7.0,
        sleep_shared_gaussian_posterior_nll=8.0,
        sleep_moment_matching_mean_mse=9.0,
        sleep_moment_matching_variance_mse=10.0,
        mutual_information=11.0,
        recognition_categorical_prior_kl=12.0,
        recognition_conditional_codebook_kl=13.0,
        recognition_soft_commitment_mse_per_dimension=14.0,
        recognition_standard_normal_kl=15.0,
    )

    print_epoch_metrics(
        training_metrics,
        make_validation_metrics(),
        objective_config=objective_config,
        num_latent_scalars=12,
        shared_latent_enabled=True,
    )
    output = capsys.readouterr().out

    assert "Generative objective:      8.050000" in output
    assert "Recognition objective:    32.800000" in output
    assert "Wake shared-latent prior NLL" in output
    assert "Sleep shared Gaussian posterior NLL" in output
    assert "raw=    5.000000" in output
    assert "raw=    8.000000" in output
    assert "Latent scalars per observation: 12" in output
    assert "Wake codebook NLL/scalar:       0.333333 nats" in output
    assert "Sleep conditional NLL/scalar:  0.583333 nats" in output
    assert "Wake shared-prior NLL/scalar:  0.416667 nats" in output
    assert "Sleep shared-posterior NLL/scalar: 0.666667 nats" in output

