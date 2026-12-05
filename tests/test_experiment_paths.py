
from pathlib import Path

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.paths import ExperimentPaths


def test_default_experiment_paths_preserve_existing_names():
    paths = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )

    assert paths.checkpoint_dir == Path("checkpoints/mnist_ws_seed42")
    assert paths.latest.name == "latest.pt"
    assert paths.best_wake.name == "best.pt"
    assert paths.history.name == "history.json"


def test_stage2_experiment_path():
    paths = ExperimentPaths.create(
        ExperimentOptions(
            initialization="posterior-codebook",
            mutual_information_weight=0.5,
        ),
        ExperimentSettings(),
    )

    assert paths.checkpoint_dir == Path(
        "checkpoints/mnist_ws_seed42_mi_0p5_init_posterior_codebook"
    )


def test_stage3_experiment_paths():
    for estimator in ("sampled", "analytic"):
        paths = ExperimentPaths.create(
            ExperimentOptions(
                initialization="stage2-checkpoint",
                wake_codebook_estimator=estimator,
                mutual_information_weight=0.5,
            ),
            ExperimentSettings(),
        )

        assert paths.checkpoint_dir.name == (
            f"mnist_ws_seed42_mi_0p5_stage3_{estimator}"
        )


def test_checkpoint_files_include_temporary_paths():
    paths = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )

    assert paths.latest.with_name("latest.pt.tmp") in paths.checkpoint_files
    assert paths.history.with_name("history.json.tmp") in paths.checkpoint_files
