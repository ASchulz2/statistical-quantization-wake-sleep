
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from statistical_wake_sleep.evaluation import ValidationMetrics


@dataclass(slots=True)
class ExperimentState:
    """Mutable state of one experiment and its validation history."""

    validation_history: list[dict[str, Any]] = field(default_factory=list)

    best_validation_wake_loss: float = math.inf
    best_validation_soft_commitment_mse_per_dimension: float = math.inf
    best_validation_reconstruction_nll: float = math.inf
    best_validation_mutual_information: float = -math.inf

    best_epoch: int = 0
    best_soft_commitment_epoch: int = 0
    best_reconstruction_nll_epoch: int = 0
    best_mutual_information_epoch: int = 0
    start_epoch: int = 0

    @property
    def completed_epochs(self) -> int:
        return len(self.validation_history)

    @classmethod
    def from_checkpoint(
        cls,
        extra_state: dict[str, Any],
        completed_epochs: int,
    ) -> ExperimentState:
        """Restore experiment state from existing checkpoint metadata."""
        if not isinstance(extra_state, dict):
            raise TypeError("extra_state must be a dictionary.")

        history = extra_state.get("validation_history", [])
        if not isinstance(history, list):
            raise ValueError("Checkpoint validation_history must be a list.")

        state = cls(
            validation_history=list(history),
            best_validation_wake_loss=float(
                extra_state.get("best_validation_wake_loss", math.inf)
            ),
            best_validation_soft_commitment_mse_per_dimension=float(
                extra_state.get(
                    "best_validation_soft_commitment_mse_per_dimension",
                    math.inf,
                )
            ),
            best_validation_reconstruction_nll=float(
                extra_state.get(
                    "best_validation_reconstruction_nll",
                    math.inf,
                )
            ),
            best_validation_mutual_information=float(
                extra_state.get(
                    "best_validation_mutual_information",
                    -math.inf,
                )
            ),
            best_epoch=int(extra_state.get("best_epoch", 0)),
            best_soft_commitment_epoch=int(
                extra_state.get("best_soft_commitment_epoch", 0)
            ),
            best_reconstruction_nll_epoch=int(
                extra_state.get("best_reconstruction_nll_epoch", 0)
            ),
            best_mutual_information_epoch=int(
                extra_state.get("best_mutual_information_epoch", 0)
            ),
            start_epoch=completed_epochs,
        )

        if len(state.validation_history) != completed_epochs:
            raise ValueError(
                "Validation history length does not match the checkpoint epoch."
            )

        state.normalize_validation_history()
        state.recover_best_mutual_information()
        state.recover_best_soft_commitment()
        state.recover_best_reconstruction_nll()

        return state

    def normalize_validation_history(self) -> None:
        """Enrich older records with diagnostics introduced in later versions."""
        self.validation_history = [
            asdict(ValidationMetrics(**record))
            for record in self.validation_history
        ]

    def recover_best_mutual_information(self) -> None:
        """Recover the best-MI epoch from history if older metadata omitted it."""
        if not self.validation_history:
            return

        if self.best_mutual_information_epoch != 0:
            return

        best_index = max(
            range(len(self.validation_history)),
            key=lambda index: (
                self.validation_history[index][
                    "mutual_information_x_k_nats"
                ]
            ),
        )

        self.best_mutual_information_epoch = best_index + 1
        self.best_validation_mutual_information = float(
            self.validation_history[best_index][
                "mutual_information_x_k_nats"
            ]
        )

    def recover_best_soft_commitment(self) -> None:
        """Recover the lowest validation soft-commitment value from history."""
        if self.best_soft_commitment_epoch != 0:
            return

        candidates = [
            (float(value), index)
            for index, record in enumerate(self.validation_history)
            if (
                record.get("recognition_soft_commitment_mse_per_dimension")
                is not None
                and math.isfinite(
                    float(
                        record[
                            "recognition_soft_commitment_mse_per_dimension"
                        ]
                    )
                )
            )
        ]
        if not candidates:
            return

        best_value, best_index = min(candidates)
        self.best_validation_soft_commitment_mse_per_dimension = best_value
        self.best_soft_commitment_epoch = best_index + 1

    def recover_best_reconstruction_nll(self) -> None:
        """Recover the lowest validation reconstruction NLL from history."""
        if self.best_reconstruction_nll_epoch != 0:
            return

        candidates = [
            (float(record["reconstruction_nll"]), index)
            for index, record in enumerate(self.validation_history)
            if (
                "reconstruction_nll" in record
                and math.isfinite(float(record["reconstruction_nll"]))
            )
        ]
        if not candidates:
            return

        best_value, best_index = min(candidates)
        self.best_validation_reconstruction_nll = best_value
        self.best_reconstruction_nll_epoch = best_index + 1

    def record_validation(
        self,
        metrics: ValidationMetrics,
        epoch: int,
    ) -> tuple[bool, bool, bool, bool]:
        """Append validation metrics and update all checkpoint criteria.

        Returns:
            (is_best_wake, is_best_mutual_information,
             is_best_soft_commitment, is_best_reconstruction_nll)
        """
        if epoch != len(self.validation_history) + 1:
            raise ValueError(
                "Validation epochs must be recorded consecutively."
            )

        mutual_information = metrics.mutual_information_x_k_nats
        if mutual_information is None:
            raise ValueError("Validation mutual information is unavailable.")

        soft_commitment = (
            metrics.recognition_soft_commitment_mse_per_dimension
        )
        if soft_commitment is None:
            raise ValueError("Validation soft commitment is unavailable.")

        if not math.isfinite(metrics.validation_wake_loss):
            raise FloatingPointError("Validation Wake loss is not finite.")

        if not math.isfinite(metrics.reconstruction_nll):
            raise FloatingPointError(
                "Validation reconstruction NLL is not finite."
            )

        if not math.isfinite(soft_commitment):
            raise FloatingPointError(
                "Validation soft commitment is not finite."
            )

        if not math.isfinite(mutual_information):
            raise FloatingPointError("Validation mutual information is not finite.")

        self.validation_history.append(asdict(metrics))

        is_best_wake = (
            metrics.validation_wake_loss < self.best_validation_wake_loss
        )

        is_best_mutual_information = (
            mutual_information > self.best_validation_mutual_information
        )
        is_best_soft_commitment = (
            soft_commitment
            < self.best_validation_soft_commitment_mse_per_dimension
        )
        is_best_reconstruction_nll = (
            metrics.reconstruction_nll
            < self.best_validation_reconstruction_nll
        )

        if is_best_wake:
            self.best_validation_wake_loss = metrics.validation_wake_loss
            self.best_epoch = epoch

        if is_best_mutual_information:
            self.best_validation_mutual_information = mutual_information
            self.best_mutual_information_epoch = epoch

        if is_best_soft_commitment:
            self.best_validation_soft_commitment_mse_per_dimension = (
                soft_commitment
            )
            self.best_soft_commitment_epoch = epoch

        if is_best_reconstruction_nll:
            self.best_validation_reconstruction_nll = (
                metrics.reconstruction_nll
            )
            self.best_reconstruction_nll_epoch = epoch

        return (
            is_best_wake,
            is_best_mutual_information,
            is_best_soft_commitment,
            is_best_reconstruction_nll,
        )

    def to_checkpoint_extra_state(
        self,
        experiment_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Serialize state using the established checkpoint metadata schema."""
        return {
            "experiment_config": experiment_config,
            "validation_history": self.validation_history,
            "best_validation_wake_loss": self.best_validation_wake_loss,
            "best_epoch": self.best_epoch,
            "best_validation_soft_commitment_mse_per_dimension": (
                self.best_validation_soft_commitment_mse_per_dimension
            ),
            "best_soft_commitment_epoch": self.best_soft_commitment_epoch,
            "best_validation_reconstruction_nll": (
                self.best_validation_reconstruction_nll
            ),
            "best_reconstruction_nll_epoch": (
                self.best_reconstruction_nll_epoch
            ),
            "best_validation_mutual_information": (
                self.best_validation_mutual_information
            ),
            "best_mutual_information_epoch": (
                self.best_mutual_information_epoch
            ),
        }
