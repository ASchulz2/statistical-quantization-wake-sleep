
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)

_NETWORK_CONFIGURATION_FIELDS = (
    "recognition_activation",
    "recognition_weight_init",
    "recognition_bias_init",
    "recognition_bias_value",
    "recognition_negative_slope",
    "recognition_head_weight_init",
    "recognition_head_bias_init",
    "recognition_head_bias_value",
    "recognition_conv_layers",
    "decoder_conv_layers",
    "decoder_activation",
    "decoder_weight_init",
    "decoder_bias_init",
    "decoder_bias_value",
    "decoder_negative_slope",
    "decoder_output_weight_init",
    "decoder_output_bias_init",
    "decoder_output_bias_value",
)


def _network_configuration_suffix(settings: ExperimentSettings) -> str:
    """Return a stable suffix for non-default network configuration."""
    defaults = ExperimentSettings()

    if all(
        getattr(settings, field) == getattr(defaults, field)
        for field in _NETWORK_CONFIGURATION_FIELDS
    ):
        return ""

    configuration = {
        field: getattr(settings, field)
        for field in _NETWORK_CONFIGURATION_FIELDS
        if (
            field not in {"recognition_conv_layers", "decoder_conv_layers"}
            or getattr(settings, field) != getattr(defaults, field)
        )
    }

    # Include architecture dimensions once a non-default network configuration is used.
    configuration["decoder_hidden_dims"] = settings.decoder_hidden_dims
    configuration["recognition_hidden_dims"] = settings.recognition_hidden_dims

    serialized = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    fingerprint = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:10]

    return f"_netcfg_{fingerprint}"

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
        dataset_prefix = {
            "MNIST": "mnist",
            "FashionMNIST": "fashion_mnist",
            "CIFAR10": "cifar10",
        }[settings.dataset]

        if options.categorical_prior == "pixelcnn":
            name = (
                f"{dataset_prefix}_ws_seed{settings.seed}_spatial_codebook"
                f"_pixelcnn_c{settings.prior_hidden_channels}"
                f"_l{settings.prior_layers}"
            )
        else:
            name = (
                f"{dataset_prefix}_ws_seed{settings.seed}"
                if options.learnable_prior
                else f"{dataset_prefix}_ws_seed{settings.seed}_uniform_prior"
            )

            if settings.codebook_structure == "spatial":
                name += "_spatial_codebook"

        if options.mutual_information_weight > 0.0:
            weight = (
                f"{options.mutual_information_weight:g}".replace(".", "p")
            )
            name += f"_mi_{weight}"

        if settings.codebook_structure == "spatial" or settings.latent_dim != 2:
            name += f"_d{settings.latent_dim}"

        if settings.shared_latent:
            name += "_shared_u"
            if not settings.pixelcnn_condition_on_shared_latents:
                name += "_pixelcnn_unconditional"
            if settings.shared_conditioning_layers != 4:
                name += f"_ucondl{settings.shared_conditioning_layers}"

        if options.wake_codebook_estimator == "analytic":
            name += "_wake_analytic"
        elif options.wake_codebook_estimator == "disabled":
            name += "_wake_disabled"

        if options.warmup_epochs > 0:
            tags = [
                str(options.warmup_epochs),
                f"{options.warmup_reconstruction_weight:g}".replace(".", "p"),
                f"{options.warmup_conditional_codebook_kl_weight:g}".replace(".", "p"),
                f"{options.warmup_commitment_mse_weight:g}".replace(".", "p"),
            ]
            if settings.shared_latent:
                tags.append(
                    f"{options.warmup_shared_latent_kl_weight:g}".replace(
                        ".",
                        "p",
                    )
                )
            tags.append(
                f"{options.warmup_mutual_information_weight:g}".replace(
                    ".",
                    "p",
                )
            )
            name += "_warmup" + "_".join(tags)

        recognition_objectives = options.objective_config.recognition
        if (
            recognition_objectives.conditional_codebook_kl > 0.0
            or recognition_objectives.commitment_mse > 0.0
        ):
            kl_tag = f"{recognition_objectives.conditional_codebook_kl:g}".replace(".", "p")
            commitment_tag = f"{recognition_objectives.commitment_mse:g}".replace(".", "p")
            name += f"_regkl{kl_tag}_commit{commitment_tag}"

        if settings.codebook_structure == "spatial":
            legacy_geometry = (
                (64, 8)
                if settings.dataset == "CIFAR10"
                else (49, 7)
            )
            geometry = (settings.num_components, settings.spatial_grid_size)
            if geometry != legacy_geometry:
                name += f"_m{settings.num_components}_g{settings.spatial_grid_size}"

        sleep_moment_weight = (
            options.objective_config.sleep.moment_matching
        )
        if sleep_moment_weight > 0.0:
            moment_weight = f"{sleep_moment_weight:g}".replace(".", "p")
            variance_weight = (
                f"{options.objective_config.sleep.moment_matching_variance_weight:g}"
                .replace(".", "p")
            )
            name += f"_sleepmm_{moment_weight}"
            if options.objective_config.sleep.moment_matching_variance_weight != 1.0:
                name += f"_var{variance_weight}"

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
        if options.sleep_component_sampling == "stratified":
            name += "_sleep_stratified"
        if (
            settings.batch_size != 128
            or options.sleep_diagnostics_decay != 0.99
            or options.sleep_diagnostics_min_effective_mass != 1.0
        ):
            decay = f"{options.sleep_diagnostics_decay:g}".replace(".", "p")
            min_mass = (
                f"{options.sleep_diagnostics_min_effective_mass:g}"
                .replace(".", "p")
            )
            name += (
                f"_sleepdiag_bs{settings.batch_size}"
                f"_d{decay}_mass{min_mass}"
            )
        name += _network_configuration_suffix(settings)
        return cls(checkpoint_dir=root / name)

    @property
    def warmup_dir(self) -> Path:
        return self.checkpoint_dir / "warmup"

    @property
    def warmup_latest(self) -> Path:
        return self.warmup_dir / "latest.pt"

    @property
    def warmup_history(self) -> Path:
        return self.warmup_dir / "history.json"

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
    def best_soft_commitment(self) -> Path:
        return self.checkpoint_dir / "best_soft_commitment.pt"

    @property
    def best_reconstruction_nll(self) -> Path:
        return self.checkpoint_dir / "best_reconstruction_nll.pt"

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
            self.best_soft_commitment,
            self.best_reconstruction_nll,
            self.history,
            self.warmup_latest,
            self.warmup_history,
        )
        return files + tuple(
            path.with_name(path.name + ".tmp")
            for path in files
        )
