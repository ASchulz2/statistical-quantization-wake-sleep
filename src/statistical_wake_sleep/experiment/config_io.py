"""Versioned JSON experiment configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)

SCHEMA_VERSION = 1
_SETTING_TUPLE_FIELDS = {
    "decoder_hidden_dims", "recognition_hidden_dims",
    "recognition_conv_channels", "decoder_conv_channels",
}
_OBJECTIVE_TYPES = {
    "wake": WakeLossWeights,
    "sleep": SleepLossWeights,
    "recognition": RecognitionObjectiveWeights,
    "generative_regularizers": GenerativeRegularizerWeights,
}


@dataclass(frozen=True, slots=True)
class ExperimentConfigDocument:
    """Validated experiment configuration plus its display metadata."""

    settings: ExperimentSettings
    options: ExperimentOptions
    checkpoint_root: Path
    name: str
    description: str
    schema_version: int = SCHEMA_VERSION


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def _reject_unknown_keys(payload: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"Unsupported {name} field(s): {', '.join(unknown)}.")


def _build_objective_config(payload: object) -> ObjectiveConfig:
    values = _mapping(payload, "options.objective_config")
    _reject_unknown_keys(values, set(_OBJECTIVE_TYPES), "options.objective_config")
    groups: dict[str, object] = {}
    for name, cls in _OBJECTIVE_TYPES.items():
        group_values = _mapping(values.get(name, {}), f"options.objective_config.{name}")
        allowed = {field.name for field in fields(cls)}
        _reject_unknown_keys(group_values, allowed, f"options.objective_config.{name}")
        groups[name] = cls(**group_values)
    return ObjectiveConfig(**groups)


def parse_experiment_config(
    payload: object,
    *,
    base_dir: str | Path | None = None,
    source_path: str | Path | None = None,
) -> ExperimentConfigDocument:
    """Parse and validate a JSON-compatible configuration dictionary.

    Relative data and checkpoint paths are resolved against base_dir, or the
    current working directory when omitted.
    """
    document = _mapping(payload, "configuration")
    allowed_top_level = {
        "schema_version", "name", "description", "settings", "options", "checkpoint_root",
    }
    _reject_unknown_keys(document, allowed_top_level, "configuration")

    version = document.get("schema_version", SCHEMA_VERSION)
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {version!r}; expected {SCHEMA_VERSION}.")

    root = Path(base_dir or Path.cwd()).expanduser().resolve()
    settings_values = _mapping(document.get("settings", {}), "settings").copy()
    options_values = _mapping(document.get("options", {}), "options").copy()

    setting_fields = {field.name for field in fields(ExperimentSettings)}
    legacy_prior = settings_values.pop("categorical_prior", None)
    if legacy_prior is not None:
        if "categorical_prior" in options_values:
            raise ValueError(
                "categorical_prior must be specified in either settings "
                "or options, not both."
            )
        options_values["categorical_prior"] = legacy_prior
    _reject_unknown_keys(settings_values, setting_fields, "settings")

    shared_latent = settings_values.get("shared_latent", False)
    dataset = settings_values.get("dataset", "MNIST")
    if shared_latent:
        settings_values.setdefault("codebook_structure", "spatial")
        settings_values.setdefault("recognition_architecture", "conv")
        settings_values.setdefault("decoder_architecture", "conv")

    data_dir = Path(settings_values.get("data_dir", "data")).expanduser()
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    settings_values["data_dir"] = data_dir

    for name in _SETTING_TUPLE_FIELDS:
        if name in settings_values and settings_values[name] is not None:
            value = settings_values[name]
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"settings.{name} must be a JSON array.")
            settings_values[name] = tuple(value)

    settings = ExperimentSettings(**settings_values)

    option_fields = {
        field.name for field in fields(ExperimentOptions)
        if field.name not in {"resume", "restart"}
    }
    _reject_unknown_keys(options_values, option_fields, "options")
    objective_values = options_values.pop("objective_config", None)
    if objective_values is not None:
        options_values["objective_config"] = _build_objective_config(objective_values)

    if "categorical_prior" not in options_values:
        options_values["categorical_prior"] = (
            "pixelcnn" if shared_latent or dataset == "CIFAR10"
            else ExperimentOptions().categorical_prior
        )
    options = ExperimentOptions(**options_values)
    if settings.shared_latent and options.categorical_prior != "pixelcnn":
        raise ValueError(
            "shared_latent requires options.categorical_prior='pixelcnn'."
        )
    if (
        options.objective_config.recognition.shared_latent_kl > 0.0
        and not settings.shared_latent
    ):
        raise ValueError(
            "options.objective_config.recognition.shared_latent_kl "
            "requires settings.shared_latent=true."
        )
    if (
        options.categorical_prior == "pixelcnn"
        and settings.codebook_structure != "spatial"
    ):
        raise ValueError(
            "categorical_prior='pixelcnn' requires a spatial codebook."
        )

    checkpoint_value = document.get("checkpoint_root", "checkpoints")
    if not isinstance(checkpoint_value, str) or not checkpoint_value.strip():
        raise ValueError("checkpoint_root must be a non-empty path string.")
    checkpoint_root = Path(checkpoint_value).expanduser()
    if not checkpoint_root.is_absolute():
        checkpoint_root = root / checkpoint_root

    name = document.get("name")
    if name is None and source_path is not None:
        name = Path(source_path).stem
    if name is None:
        name = "experiment"
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    description = document.get("description", "")
    if not isinstance(description, str):
        raise ValueError("description must be a string.")

    return ExperimentConfigDocument(
        settings=settings,
        options=options,
        checkpoint_root=checkpoint_root.resolve(),
        name=name,
        description=description,
        schema_version=SCHEMA_VERSION,
    )


def load_experiment_config(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> ExperimentConfigDocument:
    """Load a versioned JSON configuration from disk."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Experiment configuration not found: {config_path}")
    try:
        with config_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {config_path} at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    return parse_experiment_config(payload, base_dir=base_dir, source_path=config_path)


def validate_config_text(
    text: str,
    *,
    base_dir: str | Path | None = None,
) -> ExperimentConfigDocument:
    """Parse JSON editor contents and run complete experiment validation."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error
    return parse_experiment_config(payload, base_dir=base_dir)


def save_experiment_config(
    path: str | Path,
    payload: object,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Validate and atomically save a user-editable experiment config."""
    parse_experiment_config(payload, base_dir=base_dir, source_path=path)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
        temporary.replace(target)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return target
