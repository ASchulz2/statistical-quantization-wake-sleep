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
    """Estimate categorical information from recognition probabilities.

    For a global code, this is I_q(X; K). For a spatial code, it is the sum
    of the 49 position-wise marginal informations I_q(X; K_l). The latter
    is a local information reward, not the joint map information when
    aggregate component assignments are dependent across positions.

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
    # Estimate the marginal information independently at each spatial site.
    aggregate_probabilities = probabilities.mean(dim=0)

    tiny = torch.finfo(probabilities.dtype).tiny
    conditional_entropy_per_position = -(
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1).mean(dim=0)
    aggregate_entropy_per_position = -(
        aggregate_probabilities
        * aggregate_probabilities.clamp_min(tiny).log()
    ).sum(dim=-1)

    if model.codebook_structure == "spatial":
        # Preserve the additive position-wise information reward. It is not
        # the joint map mutual information when the aggregate map is dependent.
        return (
            aggregate_entropy_per_position
            - conditional_entropy_per_position
        ).sum()

    return (
        aggregate_entropy_per_position
        - conditional_entropy_per_position
    ).mean()
