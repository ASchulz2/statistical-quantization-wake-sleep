
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)


@dataclass(frozen=True, slots=True)
class ExperimentPaths:
    """Paths associated with one experiment run."""

    checkpoint_dir: Path

    @classmethod
    def create(
        cls,
        options: ExperimentOptions,
        settings: ExperimentSettings,
        root: Path = Path("checkpoints"),
    ) -> ExperimentPaths:
        name = (
            f"mnist_ws_seed{settings.seed}"
            if options.learnable_prior
            else f"mnist_ws_seed{settings.seed}_uniform_prior"
        )

        if options.mutual_information_weight > 0.0:
            weight = (
                f"{options.mutual_information_weight:g}".replace(".", "p")
            )
            name += f"_mi_{weight}"

        initialization_suffixes = {
            "stage1": "_init_stage1",
            "pixel-bias": "_init_pixel_bias",
            "recognition-only": "_init_recognition_only",
            "posterior-codebook": "_init_posterior_codebook",
        }

        if options.initialization == "stage2-checkpoint":
            name += f"_stage3_{options.wake_codebook_estimator}"
        else:
            name += initialization_suffixes.get(
                options.initialization,
                "",
            )

            if options.wake_codebook_estimator == "analytic":
                name += "_wake_analytic"
            elif options.wake_codebook_estimator == "disabled":
                name += "_wake_disabled"

        if options.codebook_update == "online-moments":
            decay = f"{options.online_moments_decay:g}".replace(".", "p")
            min_mass = (
                f"{options.online_moments_min_effective_mass:g}"
                .replace(".", "p")
            )
            variance_epsilon = (
                f"{options.online_moments_variance_epsilon:g}"
                .replace(".", "p")
            )
            name += (
                f"_codebook_online_bs{settings.batch_size}"
                f"_d{decay}_mass{min_mass}_vareps{variance_epsilon}"
            )

        return cls(checkpoint_dir=root / name)

    @property
    def latest(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    @property
    def best_wake(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    @property
    def best_mutual_information(self) -> Path:
        return self.checkpoint_dir / "best_mutual_information.pt"

    @property
    def history(self) -> Path:
        return self.checkpoint_dir / "history.json"

    @property
    def plots(self) -> Path:
        return self.checkpoint_dir / "plots"

    @property
    def diagnostics(self) -> Path:
        return self.checkpoint_dir / "diagnostics"

    @property
    def checkpoint_files(self) -> tuple[Path, ...]:
        files = (
            self.latest,
            self.best_wake,
            self.best_mutual_information,
            self.history,
        )
        return files + tuple(
            path.with_name(path.name + ".tmp")
            for path in files
        )
