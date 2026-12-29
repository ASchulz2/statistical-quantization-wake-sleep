
"""Tests for persistent experiment artifact generation."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from statistical_wake_sleep.evaluation import ComponentDigitAssociations
from statistical_wake_sleep.experiment.artifacts import (
    generate_experiment_artifacts,
)
from statistical_wake_sleep.experiment.runner import ExperimentRun


class FakeCodebook(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.variances = nn.Parameter(torch.ones(2, 2))


class FakeGenerative(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.codebook = FakeCodebook()


class FakeModel(nn.Module):
    def __init__(self, weight: float = 0.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([weight]))
        self.generative = FakeGenerative()
        self.latent_dim = 2


def make_associations() -> ComponentDigitAssociations:
    counts = torch.tensor([[2, 1], [0, 3]])
    return ComponentDigitAssociations(
        counts=counts,
        digit_given_component=torch.tensor(
            [[2 / 3, 1 / 3], [0.0, 1.0]],
            dtype=torch.float64,
        ),
        component_given_digit=torch.tensor(
            [[1.0, 0.25], [0.0, 0.75]],
            dtype=torch.float64,
        ),
        component_counts=torch.tensor([3, 3]),
        digit_counts=torch.tensor([2, 4]),
    )


def make_run(
    tmp_path: Path,
    *,
    include_mi_checkpoint: bool = True,
) -> ExperimentRun:
    checkpoint_dir = tmp_path / "checkpoints"
    plots_dir = checkpoint_dir / "plots"
    diagnostics_dir = checkpoint_dir / "diagnostics"

    checkpoint_dir.mkdir(parents=True)

    history_path = checkpoint_dir / "history.json"
    history_path.write_text("{}", encoding="utf-8")

    best_wake_path = checkpoint_dir / "best.pt"
    best_mi_path = checkpoint_dir / "best_mutual_information.pt"

    live_model = FakeModel(weight=0.0)

    torch.save(
        {"model_state_dict": FakeModel(weight=2.0).state_dict()},
        best_wake_path,
    )

    if include_mi_checkpoint:
        torch.save(
            {"model_state_dict": FakeModel(weight=9.0).state_dict()},
            best_mi_path,
        )

    components = SimpleNamespace(
        model=live_model,
        trainer=SimpleNamespace(device=torch.device("cpu")),
        data=SimpleNamespace(validation=object()),
        experiment_config={
            "seed": 42,
            "num_posterior_samples": 2,
            "wake_codebook_estimator": "analytic",
        },
    )

    state = SimpleNamespace(
        best_epoch=4,
        best_mutual_information_epoch=3,
    )

    paths = SimpleNamespace(
        history=history_path,
        best_wake=best_wake_path,
        best_mutual_information=best_mi_path,
        plots=plots_dir,
        diagnostics=diagnostics_dir,
    )

    return ExperimentRun(
        components=components,
        state=state,
        paths=paths,
    )


def install_artifact_mocks(monkeypatch):
    import statistical_wake_sleep.experiment.artifacts as artifacts

    plot_calls: list[tuple[str, float, Path]] = []
    evaluated_model_weights: list[float] = []
    evaluation_calls: list[dict[str, object]] = []

    def fake_evaluate_model(model, data_loader, **kwargs):
        evaluated_model_weights.append(float(model.weight.detach().item()))
        evaluation_calls.append(kwargs)
        return SimpleNamespace(
            recognition_component_mean_vectors=(
                (-1.0, 0.0),
                (1.0, 0.5),
            ),
            recognition_global_mean_vector=(0.0, 0.25),
            aggregate_posterior_probs=(0.6, 0.4),
        )

    def fake_plot_recognition_means(
        component_mean_vectors,
        global_mean_vector,
        aggregate_posterior_probs,
        output_path,
        *,
        checkpoint_label,
    ):
        plot_calls.append(
            (
                "recognition_component_means",
                evaluated_model_weights[-1],
                Path(output_path),
            )
        )
        return Path(output_path)

    def make_plot(name: str, path_index: int):
        def fake_plot(model, *args, **kwargs):
            output_path = Path(args[path_index])
            plot_calls.append(
                (name, float(model.weight.detach().item()), output_path)
            )
            return output_path

        return fake_plot

    monkeypatch.setattr(
        artifacts,
        "plot_experiment_history",
        lambda history_path, output_dir=None: {
            "history": Path(output_dir) / "training_history.png"
        },
    )

    monkeypatch.setattr(
        artifacts,
        "evaluate_model",
        fake_evaluate_model,
    )

    monkeypatch.setattr(
        artifacts,
        "plot_recognition_component_means",
        fake_plot_recognition_means,
    )

    monkeypatch.setattr(
        artifacts,
        "evaluate_component_digit_associations",
        lambda model, data_loader, **kwargs: make_associations(),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_reconstructions",
        make_plot("reconstructions", 1),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_generations",
        make_plot("generations", 0),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_component_generations",
        make_plot("component_generations", 0),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_prior_generation_comparison",
        make_plot("prior_generation_comparison", 0),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_component_mean_decodings",
        make_plot("component_mean_decodings", 0),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_component_probability_generations",
        make_plot("component_probability_generations", 0),
    )

    monkeypatch.setattr(
        artifacts,
        "plot_codebook_gaussians",
        make_plot("codebook_gaussians", 0),
    )

    return plot_calls, evaluation_calls


def test_generate_artifacts_loads_best_checkpoints_independently(
    tmp_path,
    monkeypatch,
) -> None:
    run = make_run(tmp_path)
    plot_calls, evaluation_calls = install_artifact_mocks(monkeypatch)

    live_weight_before = run.components.model.weight.detach().clone()

    result = generate_experiment_artifacts(run)

    # The best-Wake checkpoint must supply the reconstruction model.
    wake_weights = {
        weight
        for name, weight, path in plot_calls
        if name == "reconstructions"
    }
    assert wake_weights == {2.0}

    # All best-MI generation plots must use the independent MI checkpoint.
    mi_generation_weights = {
        weight
        for name, weight, path in plot_calls
        if name in {
            "generations",
            "component_generations",
            "prior_generation_comparison",
        }
        and "best_mi" in path.name
    }
    assert mi_generation_weights == {9.0}

    # Artifact generation must not modify the live training model.
    assert torch.equal(
        run.components.model.weight.detach(),
        live_weight_before,
    )

    assert "best_wake" in result.component_digit_tables
    assert "best_mi" in result.component_digit_tables

    assert result.component_digit_tables["best_wake"].is_file()
    assert result.component_digit_tables["best_mi"].is_file()

    assert "history" in result.plot_paths
    assert "recognition_component_means" in result.plot_paths
    assert evaluation_calls == [
        {
            "device": torch.device("cpu"),
            "seed": 43,
            "num_posterior_samples": 2,
            "wake_codebook_estimator": "analytic",
        }
    ]
    assert (
        "recognition_component_means",
        2.0,
        run.paths.plots / "recognition_component_means.png",
    ) in plot_calls
    assert "reconstructions" in result.plot_paths
    assert "codebook_gaussians" in result.plot_paths
    assert "prior_generations_best_mi" in result.plot_paths


def test_component_digit_tables_preserve_expected_csv_structure(
    tmp_path,
    monkeypatch,
) -> None:
    run = make_run(tmp_path)
    install_artifact_mocks(monkeypatch)

    result = generate_experiment_artifacts(run)

    wake_path = result.component_digit_tables["best_wake"]

    with wake_path.open(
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

    assert rows[1] == ["0", "3", "2", "1", "0.6666666666666666", "0.3333333333333333"]
    assert rows[2] == ["1", "3", "0", "3", "0.0", "1.0"]

    assert "best_wake_epoch_04" in wake_path.name

    mi_path = result.component_digit_tables["best_mi"]
    assert "best_mi_epoch_03" in mi_path.name


def test_generate_artifacts_without_best_mi_checkpoint(
    tmp_path,
    monkeypatch,
) -> None:
    run = make_run(
        tmp_path,
        include_mi_checkpoint=False,
    )
    install_artifact_mocks(monkeypatch)

    result = generate_experiment_artifacts(run)

    assert set(result.component_digit_tables) == {"best_wake"}
    assert "prior_generations_best_mi" not in result.plot_paths
    assert "component_generations_best_mi" not in result.plot_paths


def test_generate_artifacts_requires_history_file(
    tmp_path,
    monkeypatch,
) -> None:
    run = make_run(tmp_path)
    run.paths.history.unlink()
    install_artifact_mocks(monkeypatch)

    with pytest.raises(FileNotFoundError, match="Experiment history"):
        generate_experiment_artifacts(run)


def test_generate_artifacts_requires_best_wake_checkpoint(
    tmp_path,
    monkeypatch,
) -> None:
    run = make_run(tmp_path)
    run.paths.best_wake.unlink()
    install_artifact_mocks(monkeypatch)

    with pytest.raises(FileNotFoundError, match="Best-Wake checkpoint"):
        generate_experiment_artifacts(run)


def test_rgb_artifact_dispatch_uses_signed_image_geometry_and_spatial_maps(
    tmp_path,
    monkeypatch,
) -> None:
    import statistical_wake_sleep.experiment.artifacts as artifacts

    calls: dict[str, dict[str, object]] = {}

    def record_plot(name: str):
        def plot(_model, *args, **kwargs):
            output_index = 1 if name == "reconstructions" else 0
            calls[name] = {"output_path": Path(args[output_index]), **kwargs}
            return Path(args[output_index])
        return plot

    monkeypatch.setattr(
        artifacts,
        "plot_reconstructions",
        record_plot("reconstructions"),
    )
    monkeypatch.setattr(
        artifacts,
        "plot_generations",
        record_plot("prior_generations"),
    )
    monkeypatch.setattr(
        artifacts,
        "plot_spatial_prior_map_generations",
        record_plot("spatial_prior_maps"),
    )

    model = SimpleNamespace(
        observation_model="discretized_logistic",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        spatial_grid_shape=(8, 8),
        num_components=64,
        num_latent_positions=64,
    )
    run = SimpleNamespace(
        components=SimpleNamespace(
            experiment_config={
                "seed": 42,
                "image_shape": [3, 32, 32],
            },
            trainer=SimpleNamespace(device=torch.device("cpu")),
            data=SimpleNamespace(validation=object()),
        ),
        paths=SimpleNamespace(plots=tmp_path),
    )

    wake_paths = artifacts._plot_best_wake_checkpoint(model, run, 1)
    mi_paths = artifacts._plot_best_mi_checkpoint(model, run, 1)

    assert set(wake_paths) == {
        "reconstructions",
        "prior_generations",
        "spatial_prior_map_generations",
    }
    assert set(mi_paths) == {
        "prior_generations_best_mi",
        "spatial_prior_map_generations_best_mi",
    }
    assert calls["reconstructions"]["image_shape"] == (3, 32, 32)
    assert calls["prior_generations"]["image_shape"] == (3, 32, 32)
    assert calls["spatial_prior_maps"]["image_shape"] == (3, 32, 32)
    assert "spatial_component_mean_decodings" not in wake_paths


def test_shared_latent_artifacts_include_posterior_field_maps(
    tmp_path,
    monkeypatch,
) -> None:
    import statistical_wake_sleep.experiment.artifacts as artifacts

    run = make_run(tmp_path)
    run.components.model.shared_latent_enabled = True
    plot_calls, _ = install_artifact_mocks(monkeypatch)

    def fake_shared_latent_plot(
        model,
        data_loader,
        output_path,
        **kwargs,
    ):
        path = Path(output_path)
        plot_calls.append(
            (
                "shared_latent_posterior_maps",
                float(model.weight.detach().item()),
                path,
            )
        )
        return path

    monkeypatch.setattr(
        artifacts,
        "plot_shared_latent_posterior_maps",
        fake_shared_latent_plot,
    )

    result = generate_experiment_artifacts(run)

    assert "shared_latent_posterior_maps" in result.plot_paths
    assert "shared_latent_posterior_maps_best_mi" in result.plot_paths
    shared_plot_calls = [
        call for call in plot_calls
        if call[0] == "shared_latent_posterior_maps"
    ]
    assert [call[1] for call in shared_plot_calls] == [2.0, 9.0]
    assert all(call[2].is_absolute() for call in shared_plot_calls)

