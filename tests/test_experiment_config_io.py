"""Tests for native JSON experiment configuration files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from statistical_wake_sleep.experiment.config_io import (
    load_experiment_config,
    parse_experiment_config,
    save_experiment_config,
    validate_config_text,
)
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
)


def _shared_config() -> dict:
    return {
        "schema_version": 1,
        "name": "fashion-shared-test",
        "description": "Small shared-latent validation configuration.",
        "settings": {
            "dataset": "FashionMNIST",
            "data_dir": "datasets",
            "shared_latent": True,
            "num_components": 5,
            "recognition_conv_channels": [8, 16, 24],
            "decoder_conv_channels": [24, 16, 8],
        },
        "options": {
            "epochs": 7,
            "warmup_epochs": 2,
            "mutual_information_weight": 0.3,
        },
        "checkpoint_root": "runs/fashion-test",
    }


def test_parse_experiment_config_resolves_shared_latent_defaults(tmp_path: Path) -> None:
    document = parse_experiment_config(_shared_config(), base_dir=tmp_path)

    assert document.name == "fashion-shared-test"
    assert document.settings.dataset == "FashionMNIST"
    assert document.settings.shared_latent is True
    assert document.settings.codebook_structure == "spatial"
    assert document.settings.recognition_architecture == "conv"
    assert document.settings.decoder_architecture == "conv"
    assert document.settings.latent_dim == 24
    assert document.settings.recognition_conv_channels == (8, 16, 24)
    assert document.settings.decoder_conv_channels == (24, 16, 8)
    assert document.settings.data_dir == tmp_path / "datasets"
    assert document.options.categorical_prior == "pixelcnn"
    assert document.options.epochs == 7
    assert document.options.mutual_information_weight == 0.3
    assert document.checkpoint_root == tmp_path / "runs" / "fashion-test"


def test_parse_experiment_config_supports_prior_in_legacy_settings_location(
    tmp_path: Path,
) -> None:
    payload = {
        "schema_version": 1,
        "settings": {
            "dataset": "FashionMNIST",
            "categorical_prior": "pixelcnn",
            "codebook_structure": "spatial",
            "recognition_architecture": "conv",
            "decoder_architecture": "conv",
        },
        "options": {"epochs": 3},
    }

    document = parse_experiment_config(payload, base_dir=tmp_path)

    assert document.options.categorical_prior == "pixelcnn"


def test_parse_experiment_config_builds_partial_nested_objectives() -> None:
    payload = {
        "settings": {"dataset": "MNIST"},
        "options": {
            "objective_config": {
                "recognition": {"mutual_information_reward": 0.25},
                "sleep": {"moment_matching": 0.1},
            }
        },
    }

    document = parse_experiment_config(payload)

    assert document.options.objective_config == ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.25,
        ),
        sleep=SleepLossWeights(moment_matching=0.1),
    )
    assert document.options.mutual_information_weight == 0.25


def test_parse_experiment_config_defaults_pixelcnn_for_cifar10() -> None:
    document = parse_experiment_config(
        {
            "settings": {"dataset": "CIFAR10"},
            "options": {},
        }
    )

    assert document.options.categorical_prior == "pixelcnn"
    assert document.settings.codebook_structure == "spatial"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"schema_version": 2, "settings": {}, "options": {}}, "schema_version"),
        (
            {"schema_version": 1, "settings": {"unknown_setting": 1}, "options": {}},
            "Unsupported settings field",
        ),
        (
            {"schema_version": 1, "settings": {}, "options": {"unknown_option": 1}},
            "Unsupported options field",
        ),
        (
            {
                "schema_version": 1,
                "settings": {},
                "options": {
                    "objective_config": {
                        "wake": {"unknown_weight": 1},
                    }
                },
            },
            "Unsupported options.objective_config.wake field",
        ),
    ],
)
def test_parse_experiment_config_rejects_invalid_fields(
    payload: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        parse_experiment_config(payload)


def test_load_and_save_experiment_config_validate_json_round_trip(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "configs" / "experiment.json"
    payload = _shared_config()

    saved = save_experiment_config(
        config_path,
        payload,
        base_dir=tmp_path,
    )
    loaded = load_experiment_config(saved, base_dir=tmp_path)
    validated_text = validate_config_text(
        config_path.read_text(encoding="utf-8"),
        base_dir=tmp_path,
    )

    assert saved == config_path
    assert loaded.name == "fashion-shared-test"
    assert validated_text.options.epochs == 7
    assert json.loads(config_path.read_text(encoding="utf-8")) == payload


def test_load_experiment_config_reports_invalid_json(tmp_path: Path) -> None:
    config_path = tmp_path / "broken.json"
    config_path.write_text("{", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_experiment_config(config_path)



def test_default_data_dir_is_resolved_from_base_directory(tmp_path: Path) -> None:
    document = parse_experiment_config(
        {
            "settings": {"dataset": "MNIST"},
            "options": {},
        },
        base_dir=tmp_path,
    )

    assert document.settings.data_dir == tmp_path / "data"


def test_parse_experiment_config_accepts_shared_latent_kl_regularizer() -> None:
    payload = _shared_config()
    payload["options"]["objective_config"] = {
        "recognition": {
            "conditional_codebook_kl": 0.05,
            "commitment_mse": 0.05,
            "shared_latent_kl": 0.05,
        }
    }

    document = parse_experiment_config(payload)

    weights = document.options.objective_config.recognition
    assert weights.conditional_codebook_kl == 0.05
    assert weights.commitment_mse == 0.05
    assert weights.shared_latent_kl == 0.05


def test_parse_experiment_config_rejects_shared_latent_kl_without_shared_latent() -> None:
    payload = {
        "settings": {"dataset": "MNIST"},
        "options": {
            "objective_config": {
                "recognition": {"shared_latent_kl": 0.05}
            }
        },
    }

    with pytest.raises(ValueError, match="requires settings.shared_latent=true"):
        parse_experiment_config(payload)

