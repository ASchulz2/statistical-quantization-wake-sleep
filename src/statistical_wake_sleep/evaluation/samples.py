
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
):
    import numpy as np

    image = observation.detach().cpu().reshape(image_shape).numpy()

    if image_shape[0] == 1:
        return image[0]

    return np.transpose(image, (1, 2, 0))


def _draw_image(axis, observation: Tensor, image_shape: tuple[int, int, int]):
    if image_shape[0] == 1:
        axis.imshow(
            _image_array(observation, image_shape),
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
        )
    else:
        axis.imshow(
            _image_array(observation, image_shape),
            vmin=0.0,
            vmax=1.0,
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

    Reconstruction images display the Bernoulli decoder probabilities
    p_theta(x_j = 1 | z), rather than additional Bernoulli draws.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    target_device = _resolve_device(model, device)
    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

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

            component_indices, latent_vectors = model.sample_posterior(
                observations,
                generator=generator,
            )

            reconstruction_probabilities = (
                model.generative.decoder.distribution(latent_vectors).probs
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
        )
        _draw_image(
            axes[1, index],
            reconstruction_probabilities[index],
            normalized_shape,
        )

        axes[0, index].set_title(f"Input {index + 1}")
        axes[1, index].set_title(
            f"Reconstruction\nk={component_indices[index].item()}"
        )

    axes[0, 0].set_ylabel("Validation input")
    axes[1, 0].set_ylabel("Decoder probabilities")

    figure.suptitle(
        f"Posterior-sampled reconstructions — {checkpoint_label}\n"
        f"Sampling seed: {seed}"
    )
    figure.tight_layout()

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
    """Plot Bernoulli observations sampled from the complete learned prior."""
    import matplotlib

    matplotlib.use("Agg", force=True)

    import matplotlib.pyplot as plt

    _validate_positive_integer(num_images, "num_images")
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    target_device = _resolve_device(model, device)
    normalized_shape = _normalize_image_shape(
        image_shape,
        model.observation_dim,
    )

    generator = torch.Generator(device=target_device)
    generator.manual_seed(seed)

    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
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
        )

        axes[row, column].set_title(
            f"Sample {index + 1}\nk={component_indices[index].item()}"
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    figure.suptitle(
        f"Generations from learned prior — {checkpoint_label}\n"
        f"Sampling seed: {seed}"
    )
    figure.tight_layout()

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
    _validate_positive_integer(columns, "columns")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    target_device = _resolve_device(model, device)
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
            latent_vectors = (
                model.generative.codebook.sample_given_components(
                    component_indices,
                    generator=generator,
                )
            )

            observations = model.generative.decoder.sample(
                latent_vectors,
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
        )

        axes[row, column].set_title(
            f"Component {component_indices[index].item()}"
        )

    for index in range(actual_count, rows * columns):
        row, column = divmod(index, columns)
        axes[row, column].axis("off")

    figure.suptitle(
        f"Component-conditioned generations — {checkpoint_label}\n"
        "Equal sample count per component; categorical prior bypassed"
    )
    figure.tight_layout()

    return _save_figure(figure, output_path)
