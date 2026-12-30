
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _resolve_device(
    model: WakeSleepModel,
    device: torch.device | str | None,
) -> torch.device:
    parameter = next(model.parameters(), None)

    if parameter is None:
        raise ValueError("The model must have at least one parameter.")

    model_device = parameter.device
    target_device = (
        model_device if device is None else torch.device(device)
    )

    if target_device.type == "cuda" and target_device.index is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        target_device = torch.device(
            "cuda",
            torch.cuda.current_device(),
        )

    if target_device != model_device:
        raise ValueError(
            f"Model is on {model_device}, but requested device is "
            f"{target_device}."
        )

    return target_device


def _normalize_image_shape(
    image_shape: tuple[int, ...],
    observation_dim: int,
) -> tuple[int, int, int]:
    if len(image_shape) == 2:
        normalized = (1, *image_shape)
    elif len(image_shape) == 3:
        normalized = image_shape
    else:
        raise ValueError(
            "image_shape must be (height, width) or "
            "(channels, height, width)."
        )

    if any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0
        for size in normalized
    ):
        raise ValueError("Image dimensions must be positive integers.")

    channels, height, width = normalized

    if channels not in (1, 3):
        raise ValueError("Only grayscale and RGB images are supported.")

    if channels * height * width != observation_dim:
        raise ValueError(
            f"image_shape {normalized} contains "
            f"{channels * height * width} values, but the model expects "
            f"{observation_dim}."
        )

    return normalized


def _prepare_observations(
    batch: object,
    observation_dim: int,
    device: torch.device,
) -> Tensor:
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


def _collect_observations(
    data_loader: Iterable[object],
    num_images: int,
    observation_dim: int,
    device: torch.device,
) -> Tensor:
    """Collect the first num_images in the deterministic loader order."""
    collected: list[Tensor] = []
    collected_count = 0

    for batch in data_loader:
        observations = _prepare_observations(
            batch,
            observation_dim,
            device,
        )

        remaining = num_images - collected_count
        selected = observations[:remaining]

        collected.append(selected)
        collected_count += selected.shape[0]

        if collected_count >= num_images:
            break

    if not collected:
        raise ValueError("data_loader produced no observations.")

    return torch.cat(collected, dim=0)


def _image_array(
    observation: Tensor,
    image_shape: tuple[int, int, int],
    *,
    signed_rgb: bool = False,
):
    import numpy as np

    image = observation.detach().cpu().reshape(image_shape).numpy()

    if signed_rgb and image_shape[0] == 3:
        image = np.clip((image + 1.0) * 0.5, 0.0, 1.0)

    if image_shape[0] == 1:
        return image[0]

    return np.transpose(image, (1, 2, 0))


def _draw_image(
    axis,
    observation: Tensor,
    image_shape: tuple[int, int, int],
    *,
    signed_rgb: bool = False,
):
    if image_shape[0] == 1:
        axis.imshow(
            _image_array(observation, image_shape),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
    else:
        axis.imshow(
            _image_array(
                observation,
                image_shape,
                signed_rgb=signed_rgb,
            ),
            vmin=0.0,
            vmax=1.0,
        )

    axis.set_xticks([])
    axis.set_yticks([])


def _validate_spatial_pixelcnn_model(
    model: WakeSleepModel,
) -> tuple[int, int]:
    """Return the validated spatial grid shape for a PixelCNN model."""
    grid_shape = model.spatial_grid_shape
    if (
        model.codebook_structure != "spatial"
        or model.categorical_prior != "pixelcnn"
        or not isinstance(grid_shape, tuple)
        or len(grid_shape) != 2
        or any(
            isinstance(size, bool) or not isinstance(size, int) or size <= 0
            for size in grid_shape
        )
        or model.num_components <= 0
        or model.num_latent_positions != grid_shape[0] * grid_shape[1]
    ):
        raise ValueError(
            "Spatial prior-map plots require a spatial codebook with the "
            "PixelCNN categorical prior and consistent grid geometry."
        )

    return grid_shape


def _draw_component_map(
    axis,
    component_indices: Tensor,
    *,
    grid_shape: tuple[int, int],
    num_components: int,
) -> None:
    """Draw and annotate a spatial component map of arbitrary grid size."""
    expected_positions = grid_shape[0] * grid_shape[1]
    if component_indices.numel() != expected_positions:
        raise ValueError(
            f"A {grid_shape[0]} x {grid_shape[1]} component map must contain "
            f"{expected_positions} assignments."
        )

    component_map = (
        component_indices.detach()
        .to(device="cpu")
        .reshape(grid_shape)
        .numpy()
    )
    axis.imshow(
        component_map,
        cmap="turbo",
        vmin=-0.5,
        vmax=num_components - 0.5,
        interpolation="nearest",
    )

    for row in range(grid_shape[0]):
        for column in range(grid_shape[1]):
            axis.text(
                column,
                row,
                str(int(component_map[row, column])),
                ha="center",
                va="center",
                fontsize=4.5,
                color="white",
            )

    axis.set_xticks([])
    axis.set_yticks([])


def _save_figure(figure, output_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        figure.savefig(
            path,
            dpi=160,
            bbox_inches="tight",
        )
    finally:
        plt.close(figure)

    return path

def _finalize_sample_figure(figure, title: str) -> None:
    """Apply consistent title styling and spacing to sample figures."""
    figure.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        y=0.992,
        linespacing=1.0,
    )

    # Reserve a fixed-height header area for the two-line figure title.
    top = 1.0 - 0.46 / figure.get_figheight()

    # Slightly reduce the grid width and height.
    figure.tight_layout(
        rect=(0.015, 0.0, 0.985, top)
    )

def plot_reconstructions(
    model: WakeSleepModel,
    data_loader: Iterable[object],
    output_path: str | Path,
    *,
    num_images: int = 8,
    seed: int = 43,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Plot validation observations and posterior-sampled reconstructions.

    Bernoulli models display their decoder probabilities. The discretized
    logistic RGB model displays a quantized RGB sample from p_theta(x | z).
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    target_device = _resolve_device(model, device)

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    signed_rgb = model.observation_model == "discretized_logistic"
    reconstruction_label = (
        "Posterior RGB samples" if signed_rgb else "Decoder probabilities"
    )
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            observations = _collect_observations(
                data_loader,
                num_images,
                model.observation_dim,
                target_device,
            )

            if model.shared_latent_enabled:
                shared_latents, component_indices, latent_vectors = (
                    model.sample_posterior_joint(
                        observations,
                        generator=generator,
                    )
                )
            else:
                component_indices, latent_vectors = model.sample_posterior(
                    observations,
                    generator=generator,
                )
                shared_latents = None

            if signed_rgb:
                reconstruction_images = model.generative.decoder.sample(
                    latent_vectors,
                    shared_latents,
                    generator=generator,
                )
            else:
                reconstruction_images = (
                    model.generative.decoder.distribution(
                        latent_vectors,
                        shared_latents,
                    ).probs
                )

    finally:
        model.train(was_training)

    actual_count = observations.shape[0]

    figure, axes = plt.subplots(
        2,
        actual_count,
        figsize=(1.8 * actual_count, 3.8),
        squeeze=False,
    )

    for index in range(actual_count):
        _draw_image(
            axes[0, index],
            observations[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        _draw_image(
            axes[1, index],
            reconstruction_images[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )

        axes[0, index].set_title(f"Input {index + 1}", fontsize=7.5, pad=3)
        if model.codebook_structure == "spatial":
            assignment_label = (
                "spatial map + shared u"
                if shared_latents is not None
                else "spatial map"
            )
        else:
            assignment_label = f"k={component_indices[index].item()}"
        axes[1, index].set_title(
            f"Reconstruction\n{assignment_label}",
            fontsize=7.5,
            pad=3,
        )

    axes[0, 0].set_ylabel("Validation input")
    axes[1, 0].set_ylabel(reconstruction_label)

    _finalize_sample_figure(
        figure,
        f"Posterior-sampled reconstructions – {checkpoint_label}\n"
        f"Sampling seed: {seed}",
    )

    return _save_figure(figure, output_path)


def plot_generations(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    num_images: int = 32,
    columns: int = 8,
    seed: int = 44,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Plot observations sampled from the complete learned generative prior.

    Grayscale Bernoulli observations are displayed directly. Discretized-
    logistic RGB samples are converted from the model's [-1, 1] range to the
    [0, 1] image display range. Shared-latent models use joint prior sampling
    so the complete (u, k, z, x) draw remains available to the visualization.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    target_device = _resolve_device(model, device)

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    signed_rgb = model.observation_model == "discretized_logistic"
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            if model.shared_latent_enabled:
                (
                    shared_latents,
                    component_indices,
                    _,
                    observations,
                ) = model.sample_prior_joint(
                    num_images,
                    generator=generator,
                )
            else:
                shared_latents = None
                component_indices, _, observations = model.sample_prior(
                    num_images,
                    generator=generator,
                )

    finally:
        model.train(was_training)

    actual_count = observations.shape[0]
    rows = math.ceil(actual_count / columns)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(1.7 * columns, 1.9 * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)

        _draw_image(
            axes[row, column],
            observations[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )

        if model.codebook_structure == "spatial":
            assignment_label = (
                "spatial map + shared u"
                if shared_latents is not None
                else "spatial map"
            )
        else:
            assignment_label = f"k={component_indices[index].item()}"
        axes[row, column].set_title(
            f"Sample {index + 1}\n{assignment_label}",
            fontsize=7.5,
            pad=3,
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    _finalize_sample_figure(
        figure,
        f"Generations from learned prior – {checkpoint_label}\n"
        f"Sampling seed: {seed}"
    )

    return _save_figure(figure, output_path)



def _validate_standard_deviation_scale(scale: float) -> None:
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not math.isfinite(scale)
        or scale < 0.0
    ):
        raise ValueError(
            "standard_deviation_scale must be finite and nonnegative."
        )


def _sample_shared_prior_latents(
    model: WakeSleepModel,
    num_samples: int,
    *,
    generator: torch.Generator,
) -> Tensor | None:
    """Sample the shared spatial field when the model includes one."""
    prior = model.generative.shared_latent_prior
    if prior is None:
        return None
    codebook = model.generative.codebook
    return prior.sample(
        num_samples,
        device=codebook.means.device,
        dtype=codebook.means.dtype,
        generator=generator,
    )


def _sample_scaled_prior_latents(
    model: WakeSleepModel,
    num_samples: int,
    standard_deviation_scale: float,
    *,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Return sampled component maps, codebook latents, and optional shared fields."""
    _validate_standard_deviation_scale(standard_deviation_scale)

    codebook = model.generative.codebook
    shared_latents = _sample_shared_prior_latents(
        model,
        num_samples,
        generator=generator,
    )
    if shared_latents is None:
        component_indices = model.generative.sample_component_indices(
            num_samples,
            generator=generator,
        )
    else:
        component_indices = model.generative.sample_component_indices(
            num_samples,
            shared_latents=shared_latents,
            generator=generator,
        )
    means = codebook.means[component_indices]
    standard_deviations = torch.sqrt(
        codebook.variances[component_indices]
    )
    noise = torch.randn(
        means.shape,
        dtype=means.dtype,
        device=means.device,
        generator=generator,
    )
    latent_vectors = (
        means + standard_deviation_scale * standard_deviations * noise
    )
    return component_indices, latent_vectors, shared_latents


def plot_generation_comparison(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    num_images: int = 32,
    columns: int = 8,
    seed: int = 44,
    standard_deviation_scale: float = 1.0,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Plot prior observations and, for Bernoulli models, decoder probabilities.

    Samples are generated from the categorical prior and the Gaussian
    codebook with the requested standard-deviation scale. Bernoulli models
    show a draw and its conditional probabilities. The RGB discretized-
    logistic model shows its quantized RGB draw, without a Bernoulli panel.

    A scale of 1 reproduces the trained Gaussian codebook distribution.
    A scale of 0 decodes component means, while other values deliberately
    change the conditional latent spread without modifying the checkpoint.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(columns, "columns")
    _validate_standard_deviation_scale(standard_deviation_scale)

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )
    target_device = _resolve_device(model, device)
    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    signed_rgb = model.observation_model == "discretized_logistic"
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            component_indices, latent_vectors, shared_latents = (
                _sample_scaled_prior_latents(
                    model,
                    num_images,
                    standard_deviation_scale,
                    generator=generator,
                )
            )
            if signed_rgb:
                observations = model.generative.decoder.sample(
                    latent_vectors,
                    shared_latents,
                    generator=generator,
                )
                probabilities = None
            else:
                probabilities = (
                    model.generative.decoder.distribution(
                        latent_vectors,
                        shared_latents,
                    ).probs
                )
                observations = torch.bernoulli(
                    probabilities,
                    generator=generator,
                )
    finally:
        model.train(was_training)

    actual_count = observations.shape[0]
    rows = math.ceil(actual_count / columns)
    total_rows = rows if signed_rgb else 2 * rows
    figure_height = 1.9 if signed_rgb else 3.8
    figure, axes = plt.subplots(
        total_rows,
        columns,
        figsize=(1.8 * columns, figure_height * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)
        _draw_image(
            axes[row, column],
            observations[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        if probabilities is not None:
            _draw_image(
                axes[rows + row, column],
                probabilities[index],
                normalized_shape,
            )
        assignment_label = (
            "spatial map"
            if model.codebook_structure == "spatial"
            else f"k={component_indices[index].item()}"
        )
        axes[row, column].set_title(
            f"Sample {index + 1} | {assignment_label}",
            fontsize=7.5,
            pad=3,
        )
        if probabilities is not None:
            axes[rows + row, column].set_title(
                f"p(x | z) | {assignment_label}",
                fontsize=7.5,
                pad=3,
            )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")
        if probabilities is not None:
            axes[rows + row, column].axis("off")

    axes[0, 0].set_ylabel(
        "Discretized-logistic RGB samples" if signed_rgb else "Bernoulli samples"
    )
    if probabilities is not None:
        axes[rows, 0].set_ylabel("Decoder probabilities")

    figure_title = (
        "Prior RGB samples"
        if signed_rgb
        else "Prior samples and decoder probabilities"
    )
    _finalize_sample_figure(
        figure,
        f"{figure_title} – {checkpoint_label}\\n"
        f"Latent standard-deviation scale: {standard_deviation_scale:g} "
        f"| seed: {seed}",
    )
    return _save_figure(figure, output_path)

def plot_component_generations(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    samples_per_component: int = 2,
    columns: int = 8,
    seed: int = 45,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Generate an equal number of observations conditioned on every k.

    This deliberately bypasses the learned categorical prior. It is a
    diagnostic of p_eta(z | k) and p_theta(x | z), not a sample from the
    complete learned generative model.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(
        samples_per_component,
        "samples_per_component",
    )

    target_device = _resolve_device(model, device)
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )
    signed_rgb = model.observation_model == "discretized_logistic"

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    num_components = model.generative.num_components
    component_indices = torch.arange(
        num_components,
        device=target_device,
    ).repeat_interleave(samples_per_component)

    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            if model.codebook_structure == "spatial":
                spatial_indices = component_indices.unsqueeze(-1).expand(
                    -1, model.num_latent_positions
                )
                latent_vectors = model.generative.codebook.sample_given_components(
                    spatial_indices,
                    generator=generator,
                )
            else:
                latent_vectors = (
                    model.generative.codebook.sample_given_components(
                        component_indices,
                        generator=generator,
                    )
                )

            shared_latents = _sample_shared_prior_latents(
                model,
                latent_vectors.shape[0],
                generator=generator,
            )
            observations = model.generative.decoder.sample(
                latent_vectors,
                shared_latents,
                generator=generator,
            )

    finally:
        model.train(was_training)

    actual_count = observations.shape[0]
    rows = math.ceil(actual_count / columns)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(1.7 * columns, 1.9 * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)

        _draw_image(
            axes[row, column],
            observations[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )

        component_label = (
            f"Constant map k={component_indices[index].item()}"
            if model.codebook_structure == "spatial"
            else f"Component {component_indices[index].item()}"
        )
        axes[row, column].set_title(
            component_label,
            fontsize=7.5,
            pad=3,
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    generation_description = (
        f"Constant {model.spatial_grid_shape[0]} x "
        f"{model.spatial_grid_shape[1]} assignment map k_l=k; "
        "categorical prior bypassed"
        if model.codebook_structure == "spatial"
        else "Equal sample count per component; categorical prior bypassed"
    )
    _finalize_sample_figure(
        figure,
        f"Component-conditioned generations – {checkpoint_label}\n"
        f"{generation_description}"
    )

    return _save_figure(figure, output_path)


def plot_prior_generation_comparison(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    num_images: int = 16,
    columns: int = 8,
    seed: int = 46,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Compare Bernoulli prior draws with decoder probabilities for the same z.

    Each pair of images uses the same component index and latent vector.
    The upper grid contains x ~ p_theta(x | z); the lower grid contains
    the corresponding conditional means E[x | z] = p_theta(x_j = 1 | z).
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    target_device = _resolve_device(model, device)

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            shared_latents, component_indices, latent_vectors, observations = (
                model.sample_prior_joint(
                    num_images,
                    generator=generator,
                )
            )
            probabilities = (
                model.generative.decoder.distribution(
                    latent_vectors,
                    shared_latents,
                ).probs
            )

    finally:
        model.train(was_training)

    actual_count = observations.shape[0]
    rows = math.ceil(actual_count / columns)

    figure, axes = plt.subplots(
        rows * 2,
        columns,
        figsize=(1.8 * columns, 3.5 * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)
        component = (
            component_indices[index].item()
            if model.codebook_structure == "global"
            else None
        )

        _draw_image(
            axes[row, column],
            observations[index],
            normalized_shape,
        )
        _draw_image(
            axes[rows + row, column],
            probabilities[index],
            normalized_shape,
        )

        component_label = (
            "spatial map"
            if model.codebook_structure == "spatial"
            else f"k={component}"
        )
        axes[row, column].set_title(
            f"Bernoulli draw\n{component_label}",
            fontsize=7.5,
            pad=3
        )
        axes[rows + row, column].set_title(
            f"Decoder probabilities\n{component_label}",
            fontsize=7.5,
            pad=3
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")
        axes[rows + row, column].axis("off")

    axes[0, 0].set_ylabel("Prior samples")
    axes[rows, 0].set_ylabel("Conditional means")

    _finalize_sample_figure(
        figure,
        f"Prior samples and decoder probabilities – {checkpoint_label}\n"
        f"Matched latent samples; seed: {seed}"
    )

    return _save_figure(figure, output_path)


def plot_component_mean_decodings(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    columns: int = 8,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Decode every Gaussian component mean for a component-centre diagnostic.

    Bernoulli models display their conditional probabilities. The
    discretized-logistic RGB model displays a quantized sample conditioned
    on each component mean; neither view is a sample from the full prior.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(columns, "columns")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    signed_rgb = model.observation_model == "discretized_logistic"
    generator = torch.Generator(device=_resolve_device(model, device))
    generator.manual_seed(47)
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            codebook = model.generative.codebook
            means = codebook.means
            prior_probs = (
                None
                if model.categorical_prior == "pixelcnn"
                else codebook.prior_probs
            )
            if model.codebook_structure == "spatial":
                decoder_latents = means.unsqueeze(1).expand(
                    -1, model.num_latent_positions, -1
                )
            else:
                decoder_latents = means
            shared_latents = _sample_shared_prior_latents(
                model,
                model.generative.num_components,
                generator=generator,
            )
            if signed_rgb:
                image_outputs = model.generative.decoder.sample(
                    decoder_latents,
                    shared_latents,
                    generator=generator,
                )
            else:
                image_outputs = (
                    model.generative.decoder.distribution(
                        decoder_latents,
                        shared_latents,
                    ).probs
                )

    finally:
        model.train(was_training)

    num_components = image_outputs.shape[0]
    rows = math.ceil(num_components / columns)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(1.8 * columns, 2.0 * rows),
        squeeze=False,
    )

    for index in range(num_components):
        row, column = divmod(index, columns)

        _draw_image(
            axes[row, column],
            image_outputs[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        component_label = (
            f"k={index}"
            if prior_probs is None
            else f"k={index} | pi={prior_probs[index].item():.3f}"
        )
        axes[row, column].set_title(
            component_label,
            fontsize=7.5,
            pad=3,
        )

    for index in range(num_components, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    mean_description = (
        f"Constant spatial map k_l=k; z_l = mu_k at all "
        f"{model.num_latent_positions} sites"
        if model.codebook_structure == "spatial"
        else "Each image is decoded at z = mu_k"
    )
    if signed_rgb:
        mean_description += "; quantized RGB samples"
    figure_title = (
        "RGB samples at component means"
        if signed_rgb
        else "Decoder probabilities at component means"
    )
    _finalize_sample_figure(
        figure,
        f"{figure_title} – {checkpoint_label}\n"
        f"{mean_description}"
    )

    return _save_figure(figure, output_path)


def plot_spatial_component_mean_decodings(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    num_maps: int = 16,
    columns: int = 4,
    seed: int = 48,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Decode PixelCNN-sampled spatial maps at their codebook component means.

    A complete assignment map is sampled from the PixelCNN prior. Each
    spatial latent is fixed to its selected Gaussian mean,
    z_l = mu_{k_l}; no Gaussian noise is added to the latent representation.
    Observation sampling follows the configured observation model.
    The plot pairs each spatial component map with its decoder output.
    Bernoulli decoders show conditional probabilities; the RGB discretized-
    logistic decoder shows a quantized RGB observation.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    grid_shape = _validate_spatial_pixelcnn_model(model)
    _validate_positive_integer(num_maps, "num_maps")
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )
    target_device = _resolve_device(model, device)
    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            shared_latents = _sample_shared_prior_latents(
                model,
                num_maps,
                generator=generator,
            )
            component_maps = model.generative.sample_component_indices(
                num_maps,
                shared_latents=shared_latents,
                generator=generator,
            )
            latent_means = model.generative.codebook.means[component_maps]
            signed_rgb = model.observation_model == "discretized_logistic"
            if signed_rgb:
                image_outputs = model.generative.decoder.sample(
                    latent_means,
                    shared_latents,
                    generator=generator,
                )
                image_label = "RGB sample at component means"
            else:
                image_outputs = (
                    model.generative.decoder.distribution(
                        latent_means,
                        shared_latents,
                    ).probs
                )
                image_label = "Decoder probabilities at component means"
    finally:
        model.train(was_training)

    actual_count = component_maps.shape[0]
    rows = math.ceil(actual_count / columns)
    figure, axes = plt.subplots(
        2 * rows,
        columns,
        figsize=(2.0 * columns, 4.0 * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)
        _draw_component_map(
            axes[row, column],
            component_maps[index],
            grid_shape=grid_shape,
            num_components=model.num_components,
        )
        axes[row, column].set_title(
            f"Prior map {index + 1}",
            fontsize=7.5,
            pad=3,
        )
        _draw_image(
            axes[rows + row, column],
            image_outputs[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        axes[rows + row, column].set_title(
            image_label,
            fontsize=7.0,
            pad=3,
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")
        axes[rows + row, column].axis("off")

    axes[0, 0].set_ylabel("PixelCNN assignment maps")
    axes[rows, 0].set_ylabel(
        "RGB samples at component means"
        if signed_rgb
        else "p(x | z = mu_k)"
    )

    _finalize_sample_figure(
        figure,
        f"Spatial component-mean decodings – {checkpoint_label}\n"
        f"Complete maps sampled from PixelCNN; z_l = mu_{{k_l}}; seed: {seed}",
    )
    return _save_figure(figure, output_path)


def plot_spatial_prior_map_generations(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    num_images: int = 16,
    columns: int = 4,
    seed: int = 49,
    standard_deviation_scale: float = 1.0,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Visualize PixelCNN assignment maps and their generated observations.

    Each example samples a complete spatial assignment map from PixelCNN,
    then samples latent vectors with the requested codebook standard-deviation
    scale. Bernoulli models show the observation and decoder probabilities;
    the discretized-logistic RGB model shows its quantized RGB observation.

    A scale of 1 reproduces the trained Gaussian codebook distribution; a
    scale of 0 decodes the component means.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    grid_shape = _validate_spatial_pixelcnn_model(model)
    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(columns, "columns")
    _validate_standard_deviation_scale(standard_deviation_scale)

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )
    target_device = _resolve_device(model, device)
    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    signed_rgb = model.observation_model == "discretized_logistic"
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            component_maps, latent_vectors, shared_latents = (
                _sample_scaled_prior_latents(
                    model,
                    num_images,
                    standard_deviation_scale,
                    generator=generator,
                )
            )
            if signed_rgb:
                observations = model.generative.decoder.sample(
                    latent_vectors,
                    shared_latents,
                    generator=generator,
                )
                probabilities = None
            else:
                probabilities = (
                    model.generative.decoder.distribution(
                        latent_vectors,
                        shared_latents,
                    ).probs
                )
                observations = torch.bernoulli(
                    probabilities,
                    generator=generator,
                )
    finally:
        model.train(was_training)

    actual_count = observations.shape[0]
    rows = math.ceil(actual_count / columns)
    image_row_count = 1 if signed_rgb else 2
    total_rows = (1 + image_row_count) * rows
    figure_height_per_grid_row = 3.8 if signed_rgb else 5.7
    figure, axes = plt.subplots(
        total_rows,
        columns,
        figsize=(2.0 * columns, figure_height_per_grid_row * rows),
        squeeze=False,
    )

    for index in range(actual_count):
        row, column = divmod(index, columns)
        _draw_component_map(
            axes[row, column],
            component_maps[index],
            grid_shape=grid_shape,
            num_components=model.num_components,
        )
        axes[row, column].set_title(
            f"Prior map {index + 1}",
            fontsize=7.5,
            pad=3,
        )

        _draw_image(
            axes[rows + row, column],
            observations[index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        axes[rows + row, column].set_title(
            (
                "Discretized-logistic RGB sample"
                if signed_rgb
                else "Bernoulli observation"
            ),
            fontsize=7.5,
            pad=3,
        )

        if probabilities is not None:
            _draw_image(
                axes[2 * rows + row, column],
                probabilities[index],
                normalized_shape,
            )
            axes[2 * rows + row, column].set_title(
                "Decoder probabilities",
                fontsize=7.5,
                pad=3,
            )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")
        axes[rows + row, column].axis("off")
        if probabilities is not None:
            axes[2 * rows + row, column].axis("off")

    axes[0, 0].set_ylabel(
        f"PixelCNN {grid_shape[0]} x {grid_shape[1]} maps"
    )
    axes[rows, 0].set_ylabel(
        "Generated RGB observations" if signed_rgb else "Generated observations"
    )
    if probabilities is not None:
        axes[2 * rows, 0].set_ylabel("Conditional means")

    _finalize_sample_figure(
        figure,
        f"Spatial prior-map generations – {checkpoint_label}\n"
        f"k ~ p_psi(k), z_l ~ N(mu_{{k_l}}, Sigma_{{k_l}}), "
        f"x ~ p_theta(x | z); std scale: {standard_deviation_scale:g}; "
        f"seed: {seed}",
    )
    return _save_figure(figure, output_path)


def plot_component_probability_generations(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    samples_per_component: int = 2,
    columns: int = 8,
    seed: int = 47,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Decode balanced Gaussian samples as probabilities, without Bernoulli noise.

    An equal number of z samples is drawn from each p_eta(z | k), and each
    image displays p_theta(x_j = 1 | z). The categorical prior is bypassed.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(
        samples_per_component,
        "samples_per_component",
    )

    target_device = _resolve_device(model, device)
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    num_components = model.generative.num_components
    component_indices = torch.arange(
        num_components,
        device=target_device,
    ).repeat_interleave(samples_per_component)

    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            if model.codebook_structure == "spatial":
                spatial_indices = component_indices.unsqueeze(-1).expand(
                    -1, model.num_latent_positions
                )
                latent_vectors = model.generative.codebook.sample_given_components(
                    spatial_indices,
                    generator=generator,
                )
            else:
                latent_vectors = model.generative.codebook.sample_given_components(
                    component_indices,
                    generator=generator,
                )
            shared_latents = _sample_shared_prior_latents(
                model,
                latent_vectors.shape[0],
                generator=generator,
            )
            probabilities = (
                model.generative.decoder.distribution(
                    latent_vectors,
                    shared_latents,
                ).probs
            )

    finally:
        model.train(was_training)

    actual_count = probabilities.shape[0]
    rows = math.ceil(actual_count / columns)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(1.8 * columns, 2.0 * rows),
        squeeze=False,
    )

    sample_numbers = torch.arange(
        samples_per_component,
        device=target_device,
    ).repeat(num_components)

    for index in range(actual_count):
        row, column = divmod(index, columns)

        _draw_image(
            axes[row, column],
            probabilities[index],
            normalized_shape,
        )
        axes[row, column].set_title(
            f"k={component_indices[index].item()} "
            f"| draw={sample_numbers[index].item() + 1}",
            fontsize=7.5,
            pad=3
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    _finalize_sample_figure(
        figure,
        f"Balanced component-conditioned decoder probabilities – "
        f"{checkpoint_label}\n"
        "Equal sample count per component; categorical prior bypassed; "
        f"seed: {seed}"
    )

    return _save_figure(figure, output_path)


def plot_codebook_gaussians(
    model: WakeSleepModel,
    output_path: str | Path,
    *,
    device: torch.device | str | None = None,
    checkpoint_label: str = "Model",
) -> Path:
    """Plot the two-dimensional Gaussian codebook and categorical prior weights.

    Ellipses show the 68.3% probability contour of each diagonal Gaussian.
    This contour is wider than one coordinate-wise standard deviation:
    in two dimensions its Mahalanobis radius is sqrt(chi2_2(0.683)).
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    _resolve_device(model, device)

    if model.latent_dim != 2:
        raise ValueError(
            "plot_codebook_gaussians requires a two-dimensional latent space."
        )

    with torch.no_grad():
        codebook = model.generative.codebook
        means = codebook.means.detach().cpu()
        variances = codebook.variances.detach().cpu()
        if model.categorical_prior == "pixelcnn":
            prior_generator = torch.Generator(device=codebook.means.device)
            prior_generator.manual_seed(47)
            prior_shared_latents = _sample_shared_prior_latents(
                model,
                256,
                generator=prior_generator,
            )
            prior_indices = model.generative.sample_component_indices(
                256,
                shared_latents=prior_shared_latents,
                generator=prior_generator,
            )
            prior_counts = torch.bincount(
                prior_indices.reshape(-1),
                minlength=codebook.num_components,
            ).to(dtype=torch.float64)
            prior_probs = (
                (prior_counts + 0.5)
                / (prior_counts.sum() + 0.5 * codebook.num_components)
            ).cpu()
        else:
            prior_probs = codebook.prior_probs.detach().cpu()

    num_components = model.generative.num_components
    colors = plt.get_cmap("turbo", num_components)
    contour_probability = 0.6826894921370859
    contour_scale = math.sqrt(-2.0 * math.log1p(-contour_probability))

    figure, (latent_axis, prior_axis) = plt.subplots(
        1,
        2,
        figsize=(13.5, 6.5),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    component_colors = [
        colors(index) for index in range(num_components)
    ]

    for index in range(num_components):
        color = component_colors[index]
        mean = means[index]
        variance = variances[index]

        ellipse = Ellipse(
            xy=(mean[0].item(), mean[1].item()),
            width=(
                2.0
                * contour_scale
                * math.sqrt(variance[0].item())
            ),
            height=(
                2.0
                * contour_scale
                * math.sqrt(variance[1].item())
            ),
            angle=0.0,
            facecolor=color,
            edgecolor=color,
            alpha=0.16,
            linewidth=1.2,
        )
        latent_axis.add_patch(ellipse)

    latent_axis.scatter(
        means[:, 0].numpy(),
        means[:, 1].numpy(),
        c=component_colors,
        s=30,
        edgecolors="black",
        linewidths=0.45,
        zorder=3,
    )

    for index, mean in enumerate(means):
        latent_axis.annotate(
            f"k={index}",
            (mean[0].item(), mean[1].item()),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
        )

    latent_axis.set_xlabel("$z_1$")
    latent_axis.set_ylabel("$z_2$")
    latent_axis.set_title("Gaussian codebook $p_\\eta(z \\mid k)$")
    latent_axis.set_aspect("equal", adjustable="datalim")
    latent_axis.grid(alpha=0.2)

    component_indices = list(range(num_components))
    prior_values = prior_probs.tolist()

    prior_axis.barh(
        component_indices,
        prior_values,
        color=component_colors,
        height=0.72,
    )
    prior_axis.set_yticks(component_indices)
    prior_axis.set_yticklabels(
        [f"k={index}" for index in component_indices],
        fontsize=7,
    )
    prior_axis.invert_yaxis()
    if model.categorical_prior == "pixelcnn":
        prior_axis.set_xlabel("Estimated pooled marginal probability")
        prior_axis.set_title(
            "Pooled PixelCNN prior marginals",
            fontsize=7.5,
            pad=3,
        )
    else:
        prior_axis.set_xlabel("Prior probability")
        prior_axis.set_title(
            "Categorical prior $p_\\pi(k)$",
            fontsize=7.5,
            pad=3,
        )
    prior_axis.grid(axis="x", alpha=0.2)

    maximum_probability = max(prior_values)
    label_offset = max(0.005, maximum_probability * 0.015)

    for index, probability in enumerate(prior_values):
        prior_axis.text(
            probability + label_offset,
            index,
            f"{probability:.3f}",
            va="center",
            fontsize=7,
        )

    prior_axis.set_xlim(0.0, maximum_probability * 1.22 + 1e-6)

    figure.suptitle(
        f"Statistical codebook diagnostics – {checkpoint_label}\n"
        "Ellipses enclose 68.3% Gaussian mass; bars show learned prior weights"
    )
    figure.tight_layout()

    return _save_figure(figure, output_path)


def plot_shared_latent_posterior_maps(
    model: WakeSleepModel,
    data_loader: Iterable[object],
    output_path: str | Path,
    *,
    num_images: int = 4,
    num_channels: int = 4,
    device: torch.device | str | None = None,
    image_shape: tuple[int, ...] = (1, 28, 28),
    checkpoint_label: str = "Model",
) -> Path:
    """Plot selected channel maps from q_phi(u | x) for validation images.

    Channels are selected by their between-observation variation in posterior
    means. Each selected channel is shown as a posterior-mean map and a
    posterior-standard-deviation map for each example.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(num_channels, "num_channels")
    if not model.shared_latent_enabled:
        raise ValueError(
            "Shared-latent posterior maps require shared_latent=True."
        )
    if num_channels > model.latent_dim:
        raise ValueError(
            f"num_channels must not exceed latent_dim ({model.latent_dim})."
        )

    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )
    target_device = _resolve_device(model, device)
    was_training = model.training

    try:
        model.eval()
        with torch.no_grad():
            observations = _collect_observations(
                data_loader,
                num_images,
                model.observation_dim,
                target_device,
            )
            context = model.recognition.encode_shared_context(observations)
            posterior_means = context.mean.detach()
            posterior_stds = context.variance.sqrt().detach()
    finally:
        model.train(was_training)

    # Rank channels by how much their posterior means vary across examples.
    channel_variation = posterior_means.var(
        dim=0,
        unbiased=False,
    ).mean(dim=(0, 1))
    selected_channels = torch.argsort(
        channel_variation,
        descending=True,
    )[:num_channels]

    mean_maps = posterior_means[..., selected_channels].cpu()
    standard_deviation_maps = posterior_stds[..., selected_channels].cpu()
    observations = observations.cpu()
    channel_labels = [int(value) for value in selected_channels.cpu().tolist()]

    mean_limits = mean_maps.abs().amax(dim=(0, 1, 2)).clamp_min(1e-8)
    standard_deviation_limits = (
        standard_deviation_maps.amax(dim=(0, 1, 2)).clamp_min(1e-8)
    )

    signed_rgb = model.observation_model == "discretized_logistic"
    actual_count = observations.shape[0]
    figure, axes = plt.subplots(
        2 * actual_count,
        num_channels + 1,
        figsize=(2.0 * (num_channels + 1), 1.8 * 2 * actual_count),
        squeeze=False,
        constrained_layout=True,
    )

    mean_artists = []
    standard_deviation_artists = []

    for image_index in range(actual_count):
        mean_row = 2 * image_index
        standard_deviation_row = mean_row + 1

        _draw_image(
            axes[mean_row, 0],
            observations[image_index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        _draw_image(
            axes[standard_deviation_row, 0],
            observations[image_index],
            normalized_shape,
            signed_rgb=signed_rgb,
        )
        axes[mean_row, 0].set_ylabel(
            f"Example {image_index + 1}\nInput"
        )
        axes[standard_deviation_row, 0].set_ylabel("Input")

        for channel_index, channel in enumerate(channel_labels):
            axis_mean = axes[mean_row, channel_index + 1]
            axis_standard_deviation = axes[
                standard_deviation_row,
                channel_index + 1,
            ]

            mean_image = axis_mean.imshow(
                mean_maps[image_index, :, :, channel_index].numpy(),
                cmap="coolwarm",
                interpolation="nearest",
                vmin=-float(mean_limits[channel_index]),
                vmax=float(mean_limits[channel_index]),
                origin="upper",
            )
            standard_deviation_image = axis_standard_deviation.imshow(
                standard_deviation_maps[
                    image_index,
                    :,
                    :,
                    channel_index,
                ].numpy(),
                cmap="magma",
                interpolation="nearest",
                vmin=0.0,
                vmax=float(standard_deviation_limits[channel_index]),
                origin="upper",
            )

            if image_index == 0:
                axis_mean.set_title(f"u channel {channel}")
                mean_artists.append(mean_image)
                standard_deviation_artists.append(
                    standard_deviation_image
                )
            axis_mean.set_xticks([])
            axis_mean.set_yticks([])
            axis_standard_deviation.set_xticks([])
            axis_standard_deviation.set_yticks([])

    for channel_index, channel in enumerate(channel_labels):
        figure.colorbar(
            mean_artists[channel_index],
            ax=axes[0::2, channel_index + 1].tolist(),
            shrink=0.8,
            label=f"Mean, channel {channel}",
        )
        figure.colorbar(
            standard_deviation_artists[channel_index],
            ax=axes[1::2, channel_index + 1].tolist(),
            shrink=0.8,
            label=f"Std., channel {channel}",
        )

    figure.suptitle(
        f"Shared Gaussian posterior q(u | x) — {checkpoint_label}\\n"
        "Channels ranked by between-observation variation of posterior means",
        fontsize=15,
        fontweight="bold",
        y=0.992,
        linespacing=1.0,
    )
    return _save_figure(figure, output_path)

