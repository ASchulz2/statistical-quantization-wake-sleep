from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import random
import typing

import numpy
import torch

import statistical_wake_sleep.models
import statistical_wake_sleep.objectives

WARMUP_CHECKPOINT_VERSION = 1


@dataclasses.dataclass(frozen=True, slots=True)
class WarmupEpochMetrics:
    """Sample-weighted metrics from one reconstruction warm-up epoch."""

    epoch: int
    num_samples: int
    reconstruction_nll: float
    conditional_codebook_kl: float
    commitment_mse: float
    mutual_information: float
    total_objective: float
    shared_latent_kl: float = 0.0


def _capture_rng_state() -> dict[str, typing.Any]:
    """Capture Python, NumPy, CPU, and CUDA RNG state in safe primitives."""
    numpy_state = numpy.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].astype(numpy.uint32).tolist(),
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


def _restore_rng_state(state: dict[str, typing.Any]) -> None:
    """Restore Python, NumPy, CPU, and CUDA RNG state."""
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    numpy.random.set_state(
        (
            numpy_state["bit_generator"],
            numpy.asarray(numpy_state["keys"], dtype=numpy.uint32),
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
                "Warm-up checkpoint contains CUDA RNG state, but CUDA is unavailable."
            )
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "CUDA device count differs from the warm-up checkpoint; "
                "exact RNG restoration is not possible."
            )
        torch.cuda.set_rng_state_all(cuda_states)


def _capture_loader_state(loader: object) -> dict[str, typing.Any]:
    """Capture the DataLoader generator used by the training sampler."""
    num_workers = getattr(loader, "num_workers", 0)
    if num_workers != 0:
        raise ValueError(
            "Exact warm-up resumption requires num_workers=0 because "
            "worker-local augmentation RNG states are not checkpointed."
        )
    generator = getattr(loader, "generator", None)
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("train_loader.generator must be a torch.Generator or None.")
    return {
        "num_workers": num_workers,
        "generator_present": generator is not None,
        "generator_state": (
            generator.get_state() if generator is not None else None
        ),
    }


def _restore_loader_state(state: dict[str, typing.Any], loader: object) -> None:
    """Restore the training DataLoader generator."""
    num_workers = getattr(loader, "num_workers", 0)
    if num_workers != state["num_workers"] or num_workers != 0:
        raise ValueError("Warm-up DataLoader worker configuration differs.")
    generator = getattr(loader, "generator", None)
    if (generator is not None) != state["generator_present"]:
        raise ValueError("Warm-up DataLoader generator configuration differs.")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("train_loader.generator must be a torch.Generator.")
        generator.set_state(state["generator_state"])


class ReconstructionWarmup:
    """Train recognition and decoder on real-data reconstruction before Wake-Sleep.

    The expected conditional latent mean is decoded:
        z_bar(x, position) = sum_k q_phi(k | x) m_phi(x, k).

    The statistical codebook and categorical prior are held fixed. Gradients
    update only recognition parameters and decoder parameters. Warm-up state
    is stored independently from the ordinary Wake-Sleep checkpoint so an
    interrupted warm-up can be resumed at an epoch boundary.
    """

    def __init__(
        self,
        model: statistical_wake_sleep.models.WakeSleepModel,
        *,
        learning_rate: float,
        reconstruction_weight: float,
        conditional_codebook_kl_weight: float,
        commitment_mse_weight: float,
        mutual_information_weight: float,
        shared_latent_kl_weight: float = 0.05,
        device: torch.device,
    ) -> None:
        self.model = model
        self.device = device
        self.reconstruction_weight = float(reconstruction_weight)
        self.conditional_codebook_kl_weight = float(
            conditional_codebook_kl_weight
        )
        self.commitment_mse_weight = float(commitment_mse_weight)
        self.mutual_information_weight = float(mutual_information_weight)
        self.shared_latent_kl_weight = float(shared_latent_kl_weight)
        if (
            not math.isfinite(self.shared_latent_kl_weight)
            or self.shared_latent_kl_weight < 0.0
        ):
            raise ValueError(
                "shared_latent_kl_weight must be finite and nonnegative."
            )
        parameters = [
            *model.recognition_parameters(),
            *model.generative.decoder.parameters(),
        ]
        self.optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        self.completed_epochs = 0
        self.history: list[WarmupEpochMetrics] = []

    def _prepare_observations(self, batch: object) -> torch.Tensor:
        """Extract, flatten, and transfer an image batch."""
        if isinstance(batch, torch.Tensor):
            observations = batch
        elif (
            isinstance(batch, (tuple, list))
            and batch
            and isinstance(batch[0], torch.Tensor)
        ):
            observations = batch[0]
        else:
            raise TypeError(
                "A batch must be a tensor or a tuple/list whose first "
                "element is an observation tensor."
            )
        if observations.ndim < 2 or observations.shape[0] == 0:
            raise ValueError("Warm-up batches must contain observations.")
        observations = observations.to(
            device=self.device,
            dtype=torch.float32,
        ).flatten(start_dim=1)
        if observations.shape[1] != self.model.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.model.observation_dim}, "
                f"received {observations.shape[1]}."
            )
        return observations

    def train_epoch(
        self,
        train_loader: object,
    ) -> WarmupEpochMetrics:
        """Perform one warm-up epoch and return sample-weighted metrics."""
        self.model.train()
        parameter_flags: list[tuple[torch.nn.Parameter, bool]] = []
        frozen_modules = [self.model.generative.codebook]
        if self.model.generative.spatial_prior is not None:
            frozen_modules.append(self.model.generative.spatial_prior)
        for module in frozen_modules:
            for parameter in module.parameters():
                parameter_flags.append((parameter, parameter.requires_grad))
                parameter.requires_grad_(False)

        totals = {
            "reconstruction_nll": 0.0,
            "conditional_codebook_kl": 0.0,
            "commitment_mse": 0.0,
            "mutual_information": 0.0,
            "shared_latent_kl": 0.0,
            "total_objective": 0.0,
        }
        num_samples = 0
        try:
            for batch in train_loader:
                observations = self._prepare_observations(batch)
                batch_size = observations.shape[0]
                shared_latents = None
                if self.model.shared_latent_enabled:
                    recognition_context = (
                        self.model.recognition.encode_shared_context(
                            observations
                        )
                    )
                    shared_latents = recognition_context.mean
                    posterior_parameters = (
                        self.model.recognition.conditional_parameters_from_context(
                            recognition_context,
                            shared_latents,
                        )
                    )
                    shared_latent_kl = (
                        statistical_wake_sleep.objectives.shared_latent_kl(
                            self.model,
                            observations,
                            shared_context=recognition_context,
                        )
                    )
                else:
                    posterior_parameters = self.model.recognition(observations)
                    shared_latent_kl = observations.new_zeros(())

                logits, posterior_means, _ = posterior_parameters
                responsibilities = torch.softmax(logits, dim=-1)
                expected_latents = (
                    responsibilities.unsqueeze(-1) * posterior_means
                ).sum(dim=-2)

                reconstruction_nll = -self.model.generative.decoder.log_prob(
                    observations,
                    expected_latents,
                    shared_latents,
                ).mean()
                codebook_kl = (
                    statistical_wake_sleep.objectives.conditional_codebook_kl(
                        self.model,
                        observations,
                        posterior_parameters=posterior_parameters,
                    )
                )
                commitment = (
                    statistical_wake_sleep.objectives.soft_commitment_mse(
                        self.model,
                        observations,
                        posterior_parameters=posterior_parameters,
                    )
                )
                mutual_information = (
                    statistical_wake_sleep.objectives.categorical_mutual_information(
                        self.model,
                        observations,
                        posterior_parameters=posterior_parameters,
                    )
                )
                objective = (
                    self.reconstruction_weight * reconstruction_nll
                    + self.conditional_codebook_kl_weight * codebook_kl
                    + self.commitment_mse_weight * commitment
                    - self.mutual_information_weight * mutual_information
                    + self.shared_latent_kl_weight * shared_latent_kl
                )

                self.optimizer.zero_grad(set_to_none=True)
                objective.backward()
                self.optimizer.step()

                values = {
                    "reconstruction_nll": reconstruction_nll,
                    "conditional_codebook_kl": codebook_kl,
                    "commitment_mse": commitment,
                    "mutual_information": mutual_information,
                    "shared_latent_kl": shared_latent_kl,
                    "total_objective": objective,
                }
                for name, value in values.items():
                    totals[name] += float(value.detach().item()) * batch_size
                num_samples += batch_size
        finally:
            for parameter, requires_grad in parameter_flags:
                parameter.requires_grad_(requires_grad)

        if num_samples == 0:
            raise ValueError("Warm-up DataLoader produced no observations.")

        self.completed_epochs += 1
        metrics = WarmupEpochMetrics(
            epoch=self.completed_epochs,
            num_samples=num_samples,
            **{
                name: value / num_samples
                for name, value in totals.items()
            },
        )
        self.history.append(metrics)
        return metrics

    def save_checkpoint(
        self,
        path: str | pathlib.Path,
        *,
        train_loader: object,
        experiment_config: dict[str, typing.Any],
    ) -> pathlib.Path:
        """Atomically persist warm-up model, optimizer, RNG, and loader state."""
        checkpoint_path = pathlib.Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": WARMUP_CHECKPOINT_VERSION,
            "phase": "reconstruction_warmup",
            "completed_epochs": self.completed_epochs,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": [dataclasses.asdict(metrics) for metrics in self.history],
            "experiment_config": experiment_config,
            "train_loader_state": _capture_loader_state(train_loader),
            "rng_state": _capture_rng_state(),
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
        self,
        path: str | pathlib.Path,
        *,
        train_loader: object,
        experiment_config: dict[str, typing.Any],
    ) -> None:
        """Restore a warm-up checkpoint after validating its configuration."""
        checkpoint_path = pathlib.Path(path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Warm-up checkpoint does not exist: {checkpoint_path}"
            )
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Invalid warm-up checkpoint format.")
        if checkpoint.get("format_version") != WARMUP_CHECKPOINT_VERSION:
            raise ValueError("Unsupported warm-up checkpoint version.")
        if checkpoint.get("phase") != "reconstruction_warmup":
            raise ValueError("Checkpoint is not a reconstruction warm-up checkpoint.")
        if checkpoint.get("experiment_config") != experiment_config:
            raise ValueError(
                "Warm-up checkpoint configuration differs from the current "
                "experiment. Refusing to resume with changed settings."
            )

        completed_epochs = checkpoint.get("completed_epochs")
        history = checkpoint.get("history")
        if (
            isinstance(completed_epochs, bool)
            or not isinstance(completed_epochs, int)
            or completed_epochs < 0
            or not isinstance(history, list)
            or len(history) != completed_epochs
        ):
            raise ValueError("Warm-up checkpoint epoch history is inconsistent.")

        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.completed_epochs = completed_epochs
        self.history = [
            WarmupEpochMetrics(**record)
            for record in history
        ]
        _restore_loader_state(checkpoint["train_loader_state"], train_loader)
        _restore_rng_state(checkpoint["rng_state"])

    def save_history(
        self,
        path: str | pathlib.Path,
        *,
        experiment_config: dict[str, typing.Any],
    ) -> pathlib.Path:
        """Atomically persist human-readable warm-up metrics."""
        history_path = pathlib.Path(path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "phase": "reconstruction_warmup",
            "experiment_config": experiment_config,
            "completed_epochs": self.completed_epochs,
            "epochs": [dataclasses.asdict(metrics) for metrics in self.history],
        }
        temporary_path = history_path.with_name(history_path.name + ".tmp")
        try:
            temporary_path.write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, history_path)
        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()
            raise
        return history_path
