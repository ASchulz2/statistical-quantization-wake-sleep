
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


@dataclass(frozen=True, slots=True)
class SleepObjectiveTerms:
    """Individual scalar contributions to the Sleep objective.

    Both terms are batch-mean negative log-probabilities. Gradients
    flow only through the recognition model.
    """

    categorical_posterior_nll: Tensor
    conditional_gaussian_posterior_nll: Tensor

    @property
    def total(self) -> Tensor:
        """Return the unweighted Sleep objective."""
        return (
            self.categorical_posterior_nll
            + self.conditional_gaussian_posterior_nll
        )


def sleep_objective_terms(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> SleepObjectiveTerms:
    """Compute individual recognition contributions for a Sleep phase.

    Samples from the generative model are generated without gradient
    tracking. The categorical and conditional Gaussian posterior
    contributions are evaluated separately.

    Returns:
        SleepObjectiveTerms containing two scalar batch-mean losses.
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

    log_component, log_latent = model.log_posterior_terms(
        observations,
        latent_vectors,
        component_indices,
    )

    return SleepObjectiveTerms(
        categorical_posterior_nll=-log_component.mean(),
        conditional_gaussian_posterior_nll=-log_latent.mean(),
    )


def sleep_objective(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Compute the original unweighted scalar Sleep objective.

    Retained as a backward-compatible interface.
    """
    return sleep_objective_terms(
        model,
        batch_size,
        generator=generator,
    ).total
