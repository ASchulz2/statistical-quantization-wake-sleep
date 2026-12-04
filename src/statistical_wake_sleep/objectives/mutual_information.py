from __future__ import annotations

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def categorical_mutual_information(
    model: WakeSleepModel,
    observations: Tensor,
) -> Tensor:
    """Estimate I_q(X; K) for a minibatch of real observations.

    The estimate is based on the recognition probabilities q_phi(k | x).
    Gradients flow only through the recognition model.
    """
    if observations.ndim != 2:
        raise ValueError(
            "observations must have shape (batch_size, observation_dim)."
        )

    if observations.shape[0] == 0:
        raise ValueError("observations must not be empty.")

    probabilities = model.recognition.component_probs(observations)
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