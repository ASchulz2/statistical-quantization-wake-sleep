
from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from statistical_wake_sleep.training import EpochMetrics, WakeSleepTrainer

CHECKPOINT_FORMAT_VERSION = 1


def _capture_rng_state() -> dict[str, Any]:
    """Capture global Python, NumPy, CPU, and CUDA RNG states."""
    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].astype(np.int64).tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore global Python, NumPy, CPU, and CUDA RNG states."""
    random.setstate(state["python"])

    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch_cpu"].cpu())

    cuda_states = state["torch_cuda"]

    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "The checkpoint contains CUDA RNG states, "
                "but CUDA is unavailable."
            )

        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "CUDA device count differs from the checkpoint. "
                "Exact RNG restoration is not possible."
            )

        torch.cuda.set_rng_state_all(cuda_states)


def _capture_data_loader_state(
    train_loader: object | None,
) -> dict[str, Any] | None:
    """Capture the training DataLoader generator state."""
    if train_loader is None:
        return None

    num_workers = getattr(train_loader, "num_workers", 0)

    if num_workers != 0:
        raise ValueError(
            "Exact epoch-boundary resumption currently requires "
            "num_workers=0 because dynamic binarization uses worker-local RNG."
        )

    generator = getattr(train_loader, "generator", None)

    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("train_loader.generator must be a torch.Generator or None.")

    return {
        "num_workers": num_workers,
        "generator_present": generator is not None,
        "generator_state": (
            generator.get_state() if generator is not None else None
        ),
    }


def _restore_data_loader_state(
    state: dict[str, Any] | None,
    train_loader: object | None,
) -> None:
    """Restore the training DataLoader generator state."""
    if state is None:
        return

    if train_loader is None:
        raise ValueError(
            "This checkpoint contains DataLoader state. "
            "Pass the training DataLoader to load_checkpoint()."
        )

    num_workers = getattr(train_loader, "num_workers", 0)
    if num_workers != state["num_workers"]:
        raise ValueError("DataLoader num_workers differs from the checkpoint.")

    if num_workers != 0:
        raise ValueError(
            "Exact resumption currently requires num_workers=0."
        )

    generator = getattr(train_loader, "generator", None)
    generator_present = generator is not None

    if generator_present != state["generator_present"]:
        raise ValueError(
            "DataLoader generator configuration differs from the checkpoint."
        )

    if generator_present:
        if not isinstance(generator, torch.Generator):
            raise TypeError("train_loader.generator must be a torch.Generator.")

        generator.set_state(state["generator_state"])


def save_checkpoint(
    path: str | Path,
    trainer: WakeSleepTrainer,
    *,
    train_loader: object | None = None,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a resumable Wake-Sleep training checkpoint.

    Extra state must contain only tensors and weights-only-compatible
    Python data such as dictionaries, lists, tuples, strings, numbers,
    booleans, and None.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if extra_state is not None and not isinstance(extra_state, dict):
        raise TypeError("extra_state must be a dictionary or None.")

    loader_state = _capture_data_loader_state(train_loader)

    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "completed_epochs": len(trainer.history),
        "model_state_dict": trainer.model.state_dict(),
        "generative_optimizer_state_dict": (
            trainer.generative_optimizer.state_dict()
        ),
        "recognition_optimizer_state_dict": (
            trainer.recognition_optimizer.state_dict()
        ),
        "codebook_moment_updater_state": (
            trainer.codebook_moment_updater_state_dict()
        ),
        "sleep_moment_ema_state": trainer.sleep_moment_ema_state_dict(),
        "trainer_generator_state": trainer.generator.get_state(),
        "trainer_generator_device": str(trainer.generator.device),
        "trainer_history": [
            asdict(metrics) for metrics in trainer.history
        ],
        "training_config": asdict(trainer.config),
        "device": str(trainer.device),
        "rng_state": _capture_rng_state(),
        "train_loader_state": loader_state,
        "extra_state": extra_state or {},
    }

    temporary_path = checkpoint_path.with_name(
        checkpoint_path.name + ".tmp"
    )

    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    trainer: WakeSleepTrainer,
    *,
    train_loader: object | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore a Wake-Sleep model and trainer from a checkpoint.

    The checkpoint is loaded with weights_only=True. Only load checkpoint
    files from trusted sources.

    Returns the completed epoch, saved training configuration, and extra
    experiment state.
    """
    checkpoint_path = Path(path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    version = checkpoint.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format version: {version}"
        )

    saved_generator_device = checkpoint["trainer_generator_device"]
    current_generator_device = str(trainer.generator.device)

    if saved_generator_device != current_generator_device:
        raise RuntimeError(
            "Trainer generator device differs from the checkpoint: "
            f"{saved_generator_device} versus {current_generator_device}."
        )

    trainer.model.load_state_dict(checkpoint["model_state_dict"])

    trainer.generative_optimizer.load_state_dict(
        checkpoint["generative_optimizer_state_dict"]
    )
    trainer.recognition_optimizer.load_state_dict(
        checkpoint["recognition_optimizer_state_dict"]
    )
    trainer.load_codebook_moment_updater_state(
        checkpoint.get("codebook_moment_updater_state")
    )
    trainer.load_sleep_moment_ema_state(
        checkpoint.get("sleep_moment_ema_state")
    )

    completed_epochs = checkpoint["completed_epochs"]

    if (
        isinstance(completed_epochs, bool)
        or not isinstance(completed_epochs, int)
        or completed_epochs < 0
    ):
        raise ValueError("Invalid completed epoch count in checkpoint.")

    trainer.history = [
        EpochMetrics(**metrics)
        for metrics in checkpoint["trainer_history"]
    ]

    if len(trainer.history) != completed_epochs:
        raise ValueError(
            "Checkpoint epoch count does not match its training history."
        )

    if restore_rng:
        trainer.generator.set_state(
            checkpoint["trainer_generator_state"]
        )

        _restore_data_loader_state(
            checkpoint["train_loader_state"],
            train_loader,
        )

        _restore_rng_state(checkpoint["rng_state"])

    return {
        "epoch": completed_epochs,
        "training_config": checkpoint["training_config"],
        "extra_state": checkpoint["extra_state"],
        "device": checkpoint["device"],
    }
