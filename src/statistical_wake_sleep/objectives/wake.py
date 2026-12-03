from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def wake_objective(
    model: WakeSleepModel,
    observations: Tensor,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Compute the mean negative joint log-density for a Wake phase.

    Posterior samples are generated without gradient tracking. Gradients
    therefore flow only through the generative model.
    """
    with torch.no_grad():
        component_indices, latent_vectors = model.sample_posterior(
            observations,
            generator=generator,
        )

    log_joint = model.log_joint(
        observations,
        latent_vectors,
        component_indices,
    )

    return -log_joint.mean()