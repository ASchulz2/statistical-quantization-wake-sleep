from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


@dataclass(frozen=True)
class PosteriorStatistics:
    """Recognition posterior statistics for a collection of observations."""

    responsibilities: Tensor
    means: Tensor
    variances: Tensor

    @property
    def num_samples(self) -> int:
        return self.responsibilities.shape[0]


def _validate_recognition_architecture(
    config: dict[str, object],
    model: WakeSleepModel,
) -> None:
    """Check that a checkpoint uses the model's recognition architecture."""
    expected = model.recognition.architecture
    actual = config.get("recognition_architecture", "mlp")

    if actual != expected:
        raise ValueError(
            "Incompatible recognition architecture: "
            f"expected {expected!r}, received {actual!r}."
        )


def _prepare_observations(
    batch: object,
    observation_dim: int,
    device: torch.device,
) -> Tensor:
    """Extract, flatten, and transfer observations from a loader batch."""
    if isinstance(batch, Tensor):
        observations = batch
    elif (
        isinstance(batch, (tuple, list))
        and len(batch) > 0
        and isinstance(batch[0], Tensor)
    ):
        observations = batch[0]
    else:
        raise TypeError(
            "A batch must be a tensor or a tuple/list whose first "
            "element is an observation tensor."
        )

    if observations.ndim < 2:
        raise ValueError("Observations must include a batch dimension.")

    if observations.shape[0] == 0:
        raise ValueError("Observation batches must not be empty.")

    observations = observations.to(
        device=device,
        dtype=torch.float32,
    ).flatten(start_dim=1)

    if observations.shape[1] != observation_dim:
        raise ValueError(
            f"Expected observation dimension {observation_dim}, "
            f"received {observations.shape[1]}."
        )

    return observations


def collect_posterior_statistics(
    model: WakeSleepModel,
    data_loader: Iterable[object],
) -> PosteriorStatistics:
    """Collect q(k|x), q(z|x,k) means and variances for all observations.

    The model is evaluated without gradient tracking. Observations are
    processed in batches, and the resulting statistics are stored on CPU.

    The original model training/evaluation mode is restored afterward.
    """
    parameter = next(model.parameters(), None)

    if parameter is None:
        raise ValueError("The model must contain parameters.")

    device = parameter.device
    observation_dim = model.observation_dim
    num_components = model.num_components
    latent_dim = model.latent_dim

    was_training = model.training
    model.eval()

    responsibility_batches: list[Tensor] = []
    mean_batches: list[Tensor] = []
    variance_batches: list[Tensor] = []

    try:
        with torch.no_grad():
            for batch in data_loader:
                observations = _prepare_observations(
                    batch,
                    observation_dim,
                    device,
                )

                logits, means, variances = model.recognition(observations)

                if (
                    logits.ndim < 2
                    or logits.shape[0] != observations.shape[0]
                    or logits.shape[-1] != num_components
                ):
                    raise ValueError(
                        "Recognition logits have an unexpected shape."
                    )
                expected_parameter_shape = (
                    *logits.shape[:-1],
                    num_components,
                    latent_dim,
                )

                if means.shape != expected_parameter_shape:
                    raise ValueError(
                        "Recognition means have an unexpected shape."
                    )

                if variances.shape != expected_parameter_shape:
                    raise ValueError(
                        "Recognition variances have an unexpected shape."
                    )

                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        "Recognition logits contain non-finite values."
                    )

                if not torch.isfinite(means).all():
                    raise FloatingPointError(
                        "Recognition means contain non-finite values."
                    )

                if (
                    not torch.isfinite(variances).all()
                    or torch.any(variances <= 0.0)
                ):
                    raise FloatingPointError(
                        "Recognition variances must be finite and positive."
                    )

                responsibilities = torch.softmax(logits, dim=-1)

                responsibility_batches.append(
                    responsibilities.detach().to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                )
                mean_batches.append(
                    means.detach().to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                )
                variance_batches.append(
                    variances.detach().to(
                        device="cpu",
                        dtype=torch.float32,
                    )
                )

    finally:
        model.train(was_training)

    if not responsibility_batches:
        raise ValueError("The initialization DataLoader produced no samples.")

    responsibilities = torch.cat(responsibility_batches, dim=0)
    means = torch.cat(mean_batches, dim=0)
    variances = torch.cat(variance_batches, dim=0)

    return PosteriorStatistics(
        responsibilities=responsibilities,
        means=means,
        variances=variances,
    )


def load_recognition_warmup_checkpoint(
    model: WakeSleepModel,
    checkpoint_path: str | Path,
    *,
    dataset: str = "MNIST",
    seed: int = 42,
) -> dict[str, str | int | float]:
    """Load a compatible recognition-only, MI-regularized warm-up model.

    The warm-up checkpoint must use the learned categorical prior,
    recognition-only initialization, and beta=0.5 mutual-information
    regularization. Its best-MI checkpoint must correspond to its
    completed epoch.
    """
    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Warm-up checkpoint does not exist: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid warm-up checkpoint format.")

    extra_state = checkpoint.get("extra_state")
    if not isinstance(extra_state, dict):
        raise ValueError("Warm-up checkpoint has no valid extra_state.")

    config = extra_state.get("experiment_config")
    if not isinstance(config, dict):
        raise ValueError("Warm-up checkpoint has no experiment configuration.")

    _validate_recognition_architecture(config, model)

    expected_config = {
        "dataset": dataset,
        "seed": seed,
        "num_components": model.num_components,
        "codebook_structure": model.codebook_structure,
        "latent_dim": model.latent_dim,
        "observation_dim": model.observation_dim,
        "decoder_architecture": model.generative.decoder.architecture,
        "observation_model": model.observation_model,
        "decoder_num_mixtures": model.decoder_num_mixtures,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": "recognition-only",
    }

    legacy_defaults = {
        "decoder_architecture": "mlp",
        "codebook_structure": "global",
        "observation_model": "bernoulli",
        "decoder_num_mixtures": None,
    }
    mismatches = {}
    for key, expected in expected_config.items():
        actual = config.get(key, legacy_defaults.get(key))
        if actual != expected:
            mismatches[key] = (expected, actual)

    if mismatches:
        details = "; ".join(
            f"{key}: expected {expected!r}, received {actual!r}"
            for key, (expected, actual) in mismatches.items()
        )
        raise ValueError(
            "Incompatible warm-up checkpoint configuration: " + details
        )

    completed_epochs = checkpoint.get("completed_epochs")
    best_mi_epoch = extra_state.get("best_mutual_information_epoch")
    best_mi = extra_state.get("best_validation_mutual_information")

    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs <= 0
    ):
        raise ValueError("Invalid completed epoch count in warm-up checkpoint.")

    if best_mi_epoch != completed_epochs:
        raise ValueError(
            "The supplied checkpoint is not the best-MI epoch checkpoint."
        )

    if (
        isinstance(best_mi, bool)
        or not isinstance(best_mi, (int, float))
        or not math.isfinite(best_mi)
    ):
        raise ValueError("Invalid best validation MI in warm-up checkpoint.")

    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise ValueError("Warm-up checkpoint has no model state dictionary.")

    # Strict loading also checks that the parameter shapes match.
    model.load_state_dict(model_state, strict=True)

    return {
        "checkpoint_path": str(path),
        "completed_epochs": completed_epochs,
        "best_mutual_information_epoch": best_mi_epoch,
        "best_validation_mutual_information": float(best_mi),
    }


def load_stage2_checkpoint(
    model: WakeSleepModel,
    checkpoint_path: str | Path,
    *,
    dataset: str = "MNIST",
    seed: int = 42,
) -> dict[str, str | int | float]:
    """Load a compatible best-MI Stage 2 checkpoint for Stage 3.

    Only model parameters are restored. Optimizer states are deliberately
    not inherited because Stage 3 starts a new training procedure.
    """
    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Stage 2 checkpoint does not exist: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid Stage 2 checkpoint format.")

    extra_state = checkpoint.get("extra_state")
    if not isinstance(extra_state, dict):
        raise ValueError("Stage 2 checkpoint has no valid extra_state.")

    config = extra_state.get("experiment_config")
    if not isinstance(config, dict):
        raise ValueError("Stage 2 checkpoint has no experiment configuration.")

    _validate_recognition_architecture(config, model)

    expected_config = {
        "dataset": dataset,
        "seed": seed,
        "num_components": model.num_components,
        "codebook_structure": model.codebook_structure,
        "latent_dim": model.latent_dim,
        "observation_dim": model.observation_dim,
        "decoder_architecture": model.generative.decoder.architecture,
        "observation_model": model.observation_model,
        "decoder_num_mixtures": model.decoder_num_mixtures,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": "posterior-codebook",
    }

    legacy_defaults = {
        "decoder_architecture": "mlp",
        "codebook_structure": "global",
        "observation_model": "bernoulli",
        "decoder_num_mixtures": None,
    }
    mismatches = {}
    for key, expected in expected_config.items():
        actual = config.get(key, legacy_defaults.get(key))
        if actual != expected:
            mismatches[key] = (expected, actual)

    if mismatches:
        details = "; ".join(
            f"{key}: expected {expected!r}, received {actual!r}"
            for key, (expected, actual) in mismatches.items()
        )
        raise ValueError(
            "Incompatible Stage 2 checkpoint configuration: " + details
        )

    completed_epochs = checkpoint.get("completed_epochs")
    best_mi_epoch = extra_state.get("best_mutual_information_epoch")
    best_mi = extra_state.get("best_validation_mutual_information")

    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs <= 0
    ):
        raise ValueError("Invalid completed epoch count in Stage 2 checkpoint.")

    if best_mi_epoch != completed_epochs:
        raise ValueError(
            "The supplied checkpoint is not the best-MI Stage 2 checkpoint."
        )

    if (
        isinstance(best_mi, bool)
        or not isinstance(best_mi, (int, float))
        or not math.isfinite(best_mi)
    ):
        raise ValueError("Invalid Stage 2 validation mutual information.")

    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise ValueError("Stage 2 checkpoint has no model state dictionary.")

    model.load_state_dict(model_state, strict=True)

    return {
        "checkpoint_path": str(path),
        "completed_epochs": completed_epochs,
        "best_mutual_information_epoch": best_mi_epoch,
        "best_validation_mutual_information": float(best_mi),
    }
