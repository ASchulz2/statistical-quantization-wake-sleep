from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


@dataclass(frozen=True)
class ComponentDigitAssociations:
    """Contingency statistics between predicted components and true digits."""

    counts: Tensor
    digit_given_component: Tensor
    component_given_digit: Tensor
    component_counts: Tensor
    digit_counts: Tensor

    @property
    def num_samples(self) -> int:
        return int(self.counts.sum().item())


def evaluate_component_digit_associations(
    model: WakeSleepModel,
    data_loader: Iterable[object],
    *,
    num_digits: int = 10,
    num_shared_latent_samples: int = 8,
    seed: int = 42,
) -> ComponentDigitAssociations:
    """Build a component-versus-digit contingency table.

    Component assignments use argmax_k q_phi(k | x). For shared-latent
    models, q_phi(k | x) is estimated by averaging q_phi(k | x,u) over
    Monte Carlo samples from q_phi(u | x). Labels are used exclusively for
    post-hoc evaluation.

    Returns CPU tensors:
        counts: (M, D), raw assignment counts.
        digit_given_component: (M, D), row-normalized counts.
        component_given_digit: (M, D), column-normalized counts.
        component_counts: (M,), number of observations per component.
        digit_counts: (D,), number of observations per digit.
    """
    if (
        isinstance(num_digits, bool)
        or not isinstance(num_digits, int)
        or num_digits <= 0
    ):
        raise ValueError("num_digits must be a positive integer.")

    if (
        isinstance(num_shared_latent_samples, bool)
        or not isinstance(num_shared_latent_samples, int)
        or num_shared_latent_samples <= 0
    ):
        raise ValueError(
            "num_shared_latent_samples must be a positive integer."
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError("The model must contain parameters.")

    device = parameter.device
    num_components = model.num_components
    observation_dim = model.observation_dim

    counts = torch.zeros(
        num_components * num_digits,
        dtype=torch.long,
        device=device,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    was_training = model.training
    model.eval()
    num_batches = 0

    try:
        with torch.no_grad():
            for batch in data_loader:
                if (
                    not isinstance(batch, (tuple, list))
                    or len(batch) < 2
                    or not isinstance(batch[0], Tensor)
                    or not isinstance(batch[1], Tensor)
                ):
                    raise TypeError(
                        "Each batch must contain observation and label tensors."
                    )

                observations, labels = batch[0], batch[1]

                if observations.ndim < 2 or observations.shape[0] == 0:
                    raise ValueError(
                        "Observations must contain a nonempty batch."
                    )

                observations = observations.to(
                    device=device,
                    dtype=torch.float32,
                ).flatten(start_dim=1)

                if observations.shape[1] != observation_dim:
                    raise ValueError(
                        f"Expected observation dimension {observation_dim}, "
                        f"received {observations.shape[1]}."
                    )

                if labels.ndim != 1 or labels.shape[0] != observations.shape[0]:
                    raise ValueError(
                        "Labels must have shape (batch_size,)."
                    )

                if (
                    labels.dtype == torch.bool
                    or labels.is_floating_point()
                    or labels.is_complex()
                ):
                    raise TypeError("Labels must have an integer dtype.")

                labels = labels.to(device=device, dtype=torch.long)

                if torch.any((labels < 0) | (labels >= num_digits)):
                    raise ValueError(
                        f"Labels must lie in [0, {num_digits - 1}]."
                    )

                if model.shared_latent_enabled:
                    shared_context = (
                        model.recognition.encode_shared_context(observations)
                    )
                    probability_sum = None
                    for _ in range(num_shared_latent_samples):
                        shared_latents = (
                            model.recognition.sample_shared_from_context(
                                shared_context,
                                generator=generator,
                            )
                        )
                        conditional_probabilities = (
                            model.recognition.component_probs(
                                observations,
                                shared_latents=shared_latents,
                            )
                        )
                        probability_sum = (
                            conditional_probabilities
                            if probability_sum is None
                            else probability_sum + conditional_probabilities
                        )
                    assert probability_sum is not None
                    probabilities = probability_sum / num_shared_latent_samples
                else:
                    probabilities = model.recognition.component_probs(
                        observations
                    )

                if model.codebook_structure == "spatial":
                    probabilities = probabilities.reshape(
                        -1, num_components
                    )
                    labels = labels.repeat_interleave(
                        model.num_latent_positions
                    )
                expected_shape = (labels.shape[0], num_components)
                if probabilities.shape != expected_shape:
                    raise ValueError(
                        "Recognition probabilities have an unexpected shape."
                    )

                if (
                    not torch.isfinite(probabilities).all()
                    or torch.any(probabilities < 0.0)
                ):
                    raise FloatingPointError(
                        "Recognition probabilities must be finite and nonnegative."
                    )

                assignments = probabilities.argmax(dim=-1)

                flat_indices = assignments * num_digits + labels
                counts += torch.bincount(
                    flat_indices,
                    minlength=num_components * num_digits,
                )

                num_batches += 1

    finally:
        model.train(was_training)

    if num_batches == 0:
        raise ValueError("The association DataLoader produced no batches.")

    counts = counts.reshape(num_components, num_digits).cpu()

    component_counts = counts.sum(dim=1)
    digit_counts = counts.sum(dim=0)

    digit_given_component = (
        counts.double()
        / component_counts.clamp_min(1).unsqueeze(1)
    )

    component_given_digit = (
        counts.double()
        / digit_counts.clamp_min(1).unsqueeze(0)
    )

    return ComponentDigitAssociations(
        counts=counts,
        digit_given_component=digit_given_component,
        component_given_digit=component_given_digit,
        component_counts=component_counts,
        digit_counts=digit_counts,
    )