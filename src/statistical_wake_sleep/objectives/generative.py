from __future__ import annotations

import math

from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


def categorical_prior_uniform_kl(model: WakeSleepModel) -> Tensor:
    """Compute KL(p_pi(k) || Uniform(k)).

    Gradients flow only through the categorical prior logits when the
    prior is learnable. A fixed uniform prior has an exactly zero KL.
    """
    codebook = model.generative.codebook
    if model.categorical_prior == "pixelcnn":
        # There is no single factorized categorical parameter vector to
        # regularize against a uniform distribution in an autoregressive prior.
        return codebook.means.new_zeros(())

    log_prior = codebook.log_prior_probs
    prior = codebook.prior_probs

    log_uniform = -math.log(codebook.num_components)

    return (prior * (log_prior - log_uniform)).sum()


def codebook_standard_normal_kl(model: WakeSleepModel) -> Tensor:
    """Compute the mean component KL to a standard normal reference.

    R_eta = (1 / M) sum_k KL(
        N(mu_k, diag(sigma_k^2)) || N(0, I)
    ).

    Gradients flow only through the codebook means and variances.
    """
    codebook = model.generative.codebook

    means = codebook.means
    variances = codebook.variances

    component_kl = 0.5 * (
        means.square()
        + variances
        - variances.log()
        - 1.0
    ).sum(dim=-1)

    return component_kl.mean()