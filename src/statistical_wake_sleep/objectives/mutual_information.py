from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives.recognition import (
    PosteriorParameters,
    _resolve_posterior_parameters,
)


def categorical_mutual_information(
    model: WakeSleepModel,
    observations: Tensor,
    *,
    posterior_parameters: PosteriorParameters | None = None,
) -> Tensor:
    """Estimate I_q(X; K) for a minibatch of real observations.

    The estimate is based on recognition probabilities q_phi(k | x).
    Gradients flow only through the recognition model. Precomputed posterior
    parameters may be supplied to share one recognition forward pass across
    multiple objectives.
    """
    logits, _, _ = _resolve_posterior_parameters(
        model,
        observations,
        posterior_parameters,
    )
    probabilities = torch.softmax(logits, dim=-1)
    aggregate_probabilities = probabilities.mean(dim=0)

    tiny = torch.finfo(probabilities.dtype).tiny
    conditional_entropy = -(
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1).mean()
    aggregate_entropy = -(
        aggregate_probabilities
        * aggregate_probabilities.clamp_min(tiny).log()
    ).sum()

    return aggregate_entropy - conditional_entropy
