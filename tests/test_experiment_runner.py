
"""Tests for experiment runner lifecycle and checkpoint recovery."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from statistical_wake_sleep.evaluation import ValidationMetrics
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.runner import run_experiment
from statistical_wake_sleep.experiment.state import ExperimentState
from statistical_wake_sleep.objectives import ObjectiveConfig
from statistical_wake_sleep.training import EpochMetrics


class FakeLoader:
    def __init__(self) -> None:
        self.dataset = list(range(4))

    def __len__(self) -> int:
        return 1


class FakeTrainer:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.device = torch.device("cpu")
        self.history: list[EpochMetrics] = []

    def fit(self, train_loader: object, epochs: int = 1):
        results = []

        for _ in range(epochs):
            metrics = EpochMetrics(
                epoch=len(self.history) + 1,
                wake_loss=10.0,
                sleep_loss=5.0,
                num_samples=4,
                num_batches=1,
                mutual_information=0.2,
            )
            self.history.append(metrics)
            results.append(metrics)

        return results


class FakeModel(nn.Module):
    def __init__(self, num_components: int) -> None:
        super().__init__()
        # The default global codebook has one latent position.
        self.num_latent_positions = 1
        self.generative = SimpleNamespace(
            codebook=SimpleNamespace(
                variances=torch.ones(num_components, 2)
            )
        )


def make_validation_metrics(
    num_components: int = 2,
) -> ValidationMetrics:
    probabilities = tuple(1.0 / num_components for _ in range(num_components))

    return ValidationMetrics(
        num_samples=4,
        num_batches=1,
        posterior_samples_per_observation=2,
        validation_wake_loss=11.0,
        reconstruction_nll=8.0,
        mean_posterior_entropy_nats=0.5,
        aggregate_posterior_entropy_nats=0.7,
        aggregate_posterior_perplexity=float(num_components),
        hard_components_used=num_components,
        hard_component_utilization=1.0,
        hard_component_counts=tuple(2 for _ in range(num_components)),
        aggregate_posterior_probs=probabilities,
        prior_entropy_nats=0.69,
        prior_perplexity=float(num_components),
        prior_probs=probabilities,
        codebook_variance_min=1.0,
        codebook_variance_mean=1.0,
        codebook_variance_max=1.0,
        mutual_information_x_k_nats=0.2,
        aggregate_posterior_prior_kl_nats=0.01,
        recognition_soft_commitment_mse_per_dimension=0.15,
    )


def make_components(
    settings: ExperimentSettings,
) -> SimpleNamespace:
    model = FakeModel(settings.num_components)
    trainer = FakeTrainer(model)

    data = SimpleNamespace(
        train=FakeLoader(),
        validation=FakeLoader(),
        test=FakeLoader(),
    )

    return SimpleNamespace(
        data=data,
        model=model,
        trainer=trainer,
        experiment_config={
            "dataset": settings.dataset,
            "seed": settings.seed,
            "initialization": "random",
            "wake_codebook_estimator": "sampled",
            "codebook_update": "gradient",
            "online_moments_decay": 0.99,
            "online_moments_min_effective_mass": 1.0,
            "online_moments_variance_epsilon": 1e-4,
            "mutual_information_weight": 0.0,
            "objective_config": asdict(ObjectiveConfig()),
        },
        initialization_summary={},
    )


def install_runner_mocks(
    monkeypatch,
    settings: ExperimentSettings,
):
    import statistical_wake_sleep.experiment.runner as runner

    components = make_components(settings)
    validation_metrics = make_validation_metrics(
        settings.num_components
    )

    monkeypatch.setattr(
        runner,
        "create_experiment_components",
        lambda **kwargs: components,
    )
    monkeypatch.setattr(
        runner,
        "print_model_specifications",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        runner,
        "evaluate_model",
        lambda *args, **kwargs: validation_metrics,
    )

    saved_checkpoints: list[Path] = []

    def fake_save_checkpoint(path, trainer, **kwargs):
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("checkpoint", encoding="utf-8")
        saved_checkpoints.append(checkpoint_path)
        return checkpoint_path

    monkeypatch.setattr(
        runner,
        "save_checkpoint",
        fake_save_checkpoint,
    )

    return components, validation_metrics, saved_checkpoints


def test_fresh_run_trains_and_saves_all_best_checkpoints(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    import statistical_wake_sleep.experiment.runner as runner

    settings = ExperimentSettings(num_components=2)
    options = ExperimentOptions(epochs=1)
    clock_values = iter((10.0, 13.25))
    monkeypatch.setattr(
        runner.time,
        "perf_counter",
        lambda: next(clock_values),
    )

    components, _, saved_checkpoints = install_runner_mocks(
        monkeypatch,
        settings,
    )

    result = run_experiment(
        options,
        settings,
        checkpoint_root=tmp_path,
    )

    assert result.state.completed_epochs == 1
    assert len(components.trainer.history) == 1
    assert len(result.state.validation_history) == 1
    assert result.state.epoch_runtime_seconds == [3.25]

    history_payload = json.loads(
        result.paths.history.read_text(encoding="utf-8")
    )
    assert history_payload["epochs"][0]["runtime_seconds"] == 3.25
    assert (
        history_payload["runtime_summary"][
            "total_training_validation_seconds"
        ]
        == 3.25
    )

    assert result.paths.latest in saved_checkpoints
    assert result.paths.best_wake in saved_checkpoints
    assert result.paths.best_mutual_information in saved_checkpoints
    assert result.paths.best_soft_commitment in saved_checkpoints
    assert result.paths.best_reconstruction_nll in saved_checkpoints

    assert result.paths.latest.is_file()
    assert result.paths.best_wake.is_file()
    assert result.paths.best_mutual_information.is_file()
    assert result.paths.best_soft_commitment.is_file()
    assert result.paths.best_reconstruction_nll.is_file()
    assert result.paths.history.is_file()

    output = capsys.readouterr().out
    assert "Latent positions:    1" in output
    assert "Best validation soft commitment MSE/dim: 0.150000" in output
    assert "Best validation reconstruction NLL (nats/image): 8.000000" in output
    assert "Final validation soft commitment MSE/dim: 0.150000" in output
    assert "Runtime (training + validation): 00:00:03.25" in output
    assert "Total measured time:        00:00:03.25" in output


def test_resume_recovers_interrupted_best_checkpoint_updates(
    tmp_path,
    monkeypatch,
) -> None:
    import statistical_wake_sleep.experiment.runner as runner

    settings = ExperimentSettings(num_components=2)
    options = ExperimentOptions(epochs=1, resume=True)

    components, validation_metrics, saved_checkpoints = (
        install_runner_mocks(monkeypatch, settings)
    )

    paths = runner.ExperimentPaths.create(
        options=options,
        settings=settings,
        root=tmp_path,
    )
    paths.checkpoint_dir.mkdir(parents=True)
    paths.latest.write_text("latest", encoding="utf-8")
    for best_path in (
        paths.best_wake,
        paths.best_mutual_information,
        paths.best_soft_commitment,
        paths.best_reconstruction_nll,
    ):
        best_path.write_text("stale checkpoint", encoding="utf-8")

    previous_state = ExperimentState()
    previous_state.record_validation(validation_metrics, epoch=1)
    previous_state.start_epoch = 1

    saved_extra_state = previous_state.to_checkpoint_extra_state(
        components.experiment_config
    )

    components.trainer.history.append(
        EpochMetrics(
            epoch=1,
            wake_loss=10.0,
            sleep_loss=5.0,
            num_samples=4,
            num_batches=1,
            mutual_information=0.2,
        )
    )

    monkeypatch.setattr(
        runner,
        "load_checkpoint",
        lambda *args, **kwargs: {
            "epoch": 1,
            "extra_state": saved_extra_state,
        },
    )

    result = run_experiment(
        options,
        settings,
        checkpoint_root=tmp_path,
    )

    # No extra training should occur because the target epoch is complete.
    assert len(components.trainer.history) == 1
    assert result.state.completed_epochs == 1

    # Simulate interruption after latest.pt was saved but before the best
    # criterion-specific checkpoint files were written.
    assert result.paths.best_wake in saved_checkpoints
    assert result.paths.best_mutual_information in saved_checkpoints
    assert result.paths.best_soft_commitment in saved_checkpoints
    assert result.paths.best_reconstruction_nll in saved_checkpoints
    assert result.paths.best_wake.is_file()
    assert result.paths.best_mutual_information.is_file()
    assert result.paths.best_soft_commitment.is_file()
    assert result.paths.best_reconstruction_nll.is_file()
    for best_path in (
        result.paths.best_wake,
        result.paths.best_mutual_information,
        result.paths.best_soft_commitment,
        result.paths.best_reconstruction_nll,
    ):
        assert best_path.read_text(encoding="utf-8") == "checkpoint"


def test_resume_requires_latest_checkpoint(
    tmp_path,
    monkeypatch,
) -> None:
    import statistical_wake_sleep.experiment.runner as runner

    settings = ExperimentSettings(num_components=2)
    options = ExperimentOptions(epochs=1, resume=True)

    def unexpected_factory(**kwargs):
        raise AssertionError("Factory must not run without a latest checkpoint.")

    monkeypatch.setattr(
        runner,
        "create_experiment_components",
        unexpected_factory,
    )

    import pytest

    with pytest.raises(FileNotFoundError, match="Cannot resume"):
        run_experiment(
            options,
            settings,
            checkpoint_root=tmp_path,
        )


def test_restart_removes_previous_checkpoint_files(
    tmp_path,
    monkeypatch,
) -> None:
    settings = ExperimentSettings(num_components=2)
    options = ExperimentOptions(epochs=1, restart=True)

    components, _, _ = install_runner_mocks(monkeypatch, settings)

    import statistical_wake_sleep.experiment.runner as runner

    paths = runner.ExperimentPaths.create(
        options=options,
        settings=settings,
        root=tmp_path,
    )
    paths.checkpoint_dir.mkdir(parents=True)

    for path in paths.checkpoint_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old", encoding="utf-8")

    result = run_experiment(
        options,
        settings,
        checkpoint_root=tmp_path,
    )

    assert result.state.completed_epochs == 1
    assert components.trainer.history[0].epoch == 1

def test_resume_accepts_legacy_flat_objective_configuration():
    from dataclasses import asdict

    from statistical_wake_sleep.experiment.runner import (
        _validate_resume_configuration,
    )
    from statistical_wake_sleep.objectives import (
        ObjectiveConfig,
        RecognitionObjectiveWeights,
    )

    legacy_mi_weight = 0.5

    legacy_saved_state = {
        "experiment_config": {
            "mutual_information_weight": legacy_mi_weight,
        }
    }

    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=legacy_mi_weight,
        )
    )

    current_config = {
        "initialization": "random",
        "wake_codebook_estimator": "sampled",
        "codebook_update": "gradient",
        "online_moments_decay": 0.99,
        "online_moments_min_effective_mass": 1.0,
        "online_moments_variance_epsilon": 1e-4,
        "mutual_information_weight": legacy_mi_weight,
        "objective_config": asdict(objective_config),
    }

    _validate_resume_configuration(
        legacy_saved_state,
        current_config,
    )



def test_resume_accepts_legacy_default_spatial_geometry_metadata():
    from statistical_wake_sleep.experiment.runner import (
        _validate_resume_configuration,
    )

    legacy_config = {
        "dataset": "CIFAR10",
        "num_components": 64,
        "codebook_structure": "spatial",
        "num_latent_positions": 64,
        "image_shape": [3, 32, 32],
        "prior_hidden_channels": 32,
        "prior_layers": 5,
        "initialization": "random",
        "wake_codebook_estimator": "sampled",
        "codebook_update": "gradient",
        "online_moments_decay": 0.99,
        "online_moments_min_effective_mass": 1.0,
        "online_moments_variance_epsilon": 1e-4,
        "mutual_information_weight": 0.0,
        "objective_config": asdict(ObjectiveConfig()),
    }
    current_config = {
        **legacy_config,
        "spatial_grid_size": 8,
        "spatial_grid_shape": [8, 8],
    }

    _validate_resume_configuration(
        {"experiment_config": legacy_config},
        current_config,
    )


def test_resume_rejects_a_custom_grid_that_differs_from_legacy_default():
    from statistical_wake_sleep.experiment.runner import (
        _validate_resume_configuration,
    )

    legacy_config = {
        "dataset": "CIFAR10",
        "num_components": 64,
        "codebook_structure": "spatial",
        "num_latent_positions": 64,
        "image_shape": [3, 32, 32],
        "prior_hidden_channels": 32,
        "prior_layers": 5,
        "initialization": "random",
        "wake_codebook_estimator": "sampled",
        "codebook_update": "gradient",
        "online_moments_decay": 0.99,
        "online_moments_min_effective_mass": 1.0,
        "online_moments_variance_epsilon": 1e-4,
        "mutual_information_weight": 0.0,
        "objective_config": asdict(ObjectiveConfig()),
    }
    custom_config = {
        **legacy_config,
        "num_latent_positions": 25,
        "spatial_grid_size": 5,
        "spatial_grid_shape": [5, 5],
    }

    with pytest.raises(ValueError, match="configuration differs"):
        _validate_resume_configuration(
            {"experiment_config": legacy_config},
            custom_config,
        )


def test_resume_normalizes_legacy_nested_sleep_objective_weights():
    from dataclasses import asdict

    from statistical_wake_sleep.experiment.runner import (
        _validate_resume_configuration,
    )

    legacy_objective = asdict(ObjectiveConfig())
    del legacy_objective["sleep"]["moment_matching"]
    del legacy_objective["sleep"]["moment_matching_variance_weight"]

    shared_config = {
        "dataset": "MNIST",
        "num_components": 4,
        "codebook_structure": "global",
        "num_latent_positions": 1,
        "initialization": "random",
        "wake_codebook_estimator": "sampled",
        "codebook_update": "gradient",
        "online_moments_decay": 0.99,
        "online_moments_min_effective_mass": 1.0,
        "online_moments_variance_epsilon": 1e-4,
        "mutual_information_weight": 0.0,
    }
    saved_config = {
        **shared_config,
        "objective_config": legacy_objective,
    }
    current_config = {
        **shared_config,
        "objective_config": asdict(ObjectiveConfig()),
    }

    _validate_resume_configuration(
        {"experiment_config": saved_config},
        current_config,
    )
