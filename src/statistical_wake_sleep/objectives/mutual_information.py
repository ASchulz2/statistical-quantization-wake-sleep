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

    For a global code, this estimates I_q(X;K). For a spatial code without
    shared latents, it sums position-wise marginal I_q(X;K_s), not the joint
    map information. With a shared latent, the supplied conditional logits
    estimate information in the complete context (X,U) about K; this is not
    the marginal I_q(X;K), which would require integrating q(u|x).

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
