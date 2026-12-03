from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def sleep_objective(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Compute the mean negative posterior log-density for a Sleep phase.

    Samples from the generative model are generated without gradient
    tracking. Gradients therefore flow only through the recognition model.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    with torch.no_grad():
        component_indices, latent_vectors, observations = model.sample_prior(
            batch_size,
            generator=generator,
        )

    log_posterior = model.log_posterior(
        observations,
        latent_vectors,
        component_indices,
    )

    return -log_posterior.mean()