
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

from statistical_wake_sleep.models import WakeSleepModel


@dataclass(frozen=True)
class ValidationMetrics:
    """Validation metrics for a Wake-Sleep model."""

    num_samples: int
    num_batches: int
    posterior_samples_per_observation: int

    validation_wake_loss: float
    reconstruction_nll: float

    mean_posterior_entropy_nats: float
    aggregate_posterior_entropy_nats: float
    aggregate_posterior_perplexity: float

    hard_components_used: int
    hard_component_utilization: float
    hard_component_counts: tuple[int, ...]

    aggregate_posterior_probs: tuple[float, ...]

    prior_entropy_nats: float
    prior_perplexity: float
    prior_probs: tuple[float, ...]

    codebook_variance_min: float
    codebook_variance_mean: float
    codebook_variance_max: float

    mutual_information_x_k_nats: float | None = None
    aggregate_posterior_prior_kl_nats: float | None = None

    def __post_init__(self) -> None:
        """Derive new diagnostics when loading older validation histories."""
        if self.mutual_information_x_k_nats is None:
            mutual_information = max(
                0.0,
                self.aggregate_posterior_entropy_nats
                - self.mean_posterior_entropy_nats,
            )
            object.__setattr__(
                self,
                "mutual_information_x_k_nats",
                mutual_information,
            )

        if self.aggregate_posterior_prior_kl_nats is None:
            kl_divergence = 0.0

            for posterior, prior in zip(
                self.aggregate_posterior_probs,
                self.prior_probs,
                strict=True,
            ):
                if posterior <= 0.0:
                    continue

                if prior <= 0.0:
                    kl_divergence = math.inf
                    break

                kl_divergence += posterior * math.log(posterior / prior)

            object.__setattr__(
                self,
                "aggregate_posterior_prior_kl_nats",
                max(0.0, kl_divergence),
            )


def _prepare_observations(batch: object, observation_dim: int, device: torch.device) -> Tensor:
    """Extract, flatten, and transfer observations from a loader batch."""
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

    observations = observations.to(device=device, dtype=torch.float32)
    observations = observations.flatten(start_dim=1)

    if observations.shape[1] != observation_dim:
        raise ValueError(
            f"Expected observation dimension {observation_dim}, "
            f"received {observations.shape[1]}."
        )

    return observations


def _entropy(probabilities: Tensor) -> Tensor:
    """Calculate categorical entropy in nats along the last dimension."""
    tiny = torch.finfo(probabilities.dtype).tiny
    return -(
        probabilities * probabilities.clamp_min(tiny).log()
    ).sum(dim=-1)


def evaluate_model(
    model: WakeSleepModel,
    data_loader: Iterable[object],
    device: torch.device | str | None = None,
    seed: int = 42,
    num_posterior_samples: int = 1,
) -> ValidationMetrics:
    """Evaluate validation diagnostics without modifying model parameters.

    Validation Wake loss and reconstruction NLL use Monte Carlo samples
    from q_phi(k, z | x). Categorical posterior and prior diagnostics are
    calculated directly from their probability distributions.

    The model's original training/evaluation mode is restored afterward.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if seed < 0:
        raise ValueError("seed must be nonnegative.")

    if (
        isinstance(num_posterior_samples, bool)
        or not isinstance(num_posterior_samples, int)
        or num_posterior_samples <= 0
    ):
        raise ValueError("num_posterior_samples must be a positive integer.")

    model_parameter = next(model.parameters(), None)
    if model_parameter is None:
        raise ValueError("The model must have at least one parameter.")

    model_device = model_parameter.device
    evaluation_device = (
    model_device if device is None else torch.device(device)
)

    if evaluation_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA evaluation was requested but CUDA is unavailable.")

        if evaluation_device.index is None:
            evaluation_device = torch.device("cuda", torch.cuda.current_device())

    if evaluation_device != model_device:
        raise ValueError(
            f"Model is on {model_device}, but evaluation device is "
            f"{evaluation_device}. Move the model to the requested device first."
        )

    generator = torch.Generator(device=evaluation_device)
    generator.manual_seed(seed)

    num_components = model.generative.num_components
    observation_dim = model.generative.observation_dim

    total_wake_loss = 0.0
    total_reconstruction_nll = 0.0
    total_posterior_entropy = 0.0

    posterior_probability_sum = torch.zeros(
        num_components,
        device=evaluation_device,
        dtype=torch.float64,
    )
    hard_component_counts = torch.zeros(
        num_components,
        device=evaluation_device,
        dtype=torch.long,
    )

    num_samples = 0
    num_batches = 0
    was_training = model.training

    try:
        model.eval()

        with torch.no_grad():
            for batch in data_loader:
                observations = _prepare_observations(
                    batch,
                    observation_dim,
                    evaluation_device,
                )
                batch_size = observations.shape[0]

                component_probabilities = model.recognition.component_probs(
                    observations
                ).to(dtype=torch.float64)

                posterior_probability_sum += component_probabilities.sum(
                    dim=0
                ).to(dtype=torch.float64)

                posterior_entropy = _entropy(component_probabilities)
                total_posterior_entropy += posterior_entropy.sum().item()

                assignments = component_probabilities.argmax(dim=-1)
                hard_component_counts += torch.bincount(
                    assignments,
                    minlength=num_components,
                )

                # Monte Carlo estimate of Wake loss and reconstruction NLL.
                for _ in range(num_posterior_samples):
                    component_indices, latent_vectors = model.sample_posterior(
                        observations,
                        generator=generator,
                    )

                    total_wake_loss += (
                        -model.log_joint(
                            observations,
                            latent_vectors,
                            component_indices,
                        ).sum().item()
                    )

                    total_reconstruction_nll += (
                        -model.generative.decoder.log_prob(
                            observations,
                            latent_vectors,
                        ).sum().item()
                    )

                num_samples += batch_size
                num_batches += 1

    finally:
        model.train(was_training)

    if num_batches == 0:
        raise ValueError("data_loader produced no batches.")

    aggregate_posterior = (
        posterior_probability_sum / num_samples
    ).to(dtype=torch.float64)

    prior_logits = model.generative.codebook.logits.detach().to(
        dtype=torch.float64
    )
    prior_probabilities = torch.softmax(prior_logits, dim=0)

    aggregate_entropy = _entropy(aggregate_posterior)
    prior_entropy = _entropy(prior_probabilities)

    mean_posterior_entropy = total_posterior_entropy / num_samples

    # I_q(X; K) = H(q_bar(K)) - E_x[H(q(K | x))]
    mutual_information = (
        aggregate_entropy - mean_posterior_entropy
    ).clamp_min(0.0)

    # D_KL(q_bar(K) || p_pi(K))
    tiny = torch.finfo(torch.float64).tiny

    aggregate_posterior_prior_kl = (
        aggregate_posterior
        * (
            torch.log(aggregate_posterior.clamp_min(tiny))
            - torch.log(prior_probabilities.clamp_min(tiny))
        )
    ).sum().clamp_min(0.0)

    hard_components_used = int(
        (hard_component_counts > 0).sum().item()
    )

    variances = model.generative.codebook.variances.detach()

    total_posterior_samples = num_samples * num_posterior_samples

    return ValidationMetrics(
        num_samples=num_samples,
        num_batches=num_batches,
        posterior_samples_per_observation=num_posterior_samples,
        validation_wake_loss=total_wake_loss / total_posterior_samples,
        reconstruction_nll=(
            total_reconstruction_nll / total_posterior_samples
        ),
        mean_posterior_entropy_nats=(
            total_posterior_entropy / num_samples
        ),
        aggregate_posterior_entropy_nats=aggregate_entropy.item(),
        aggregate_posterior_perplexity=aggregate_entropy.exp().item(),
        hard_components_used=hard_components_used,
        hard_component_utilization=hard_components_used / num_components,
        hard_component_counts=tuple(
            int(value) for value in hard_component_counts.cpu().tolist()
        ),
        aggregate_posterior_probs=tuple(
            float(value) for value in aggregate_posterior.cpu().tolist()
        ),
        prior_entropy_nats=prior_entropy.item(),
        prior_perplexity=prior_entropy.exp().item(),
        prior_probs=tuple(
            float(value) for value in prior_probabilities.cpu().tolist()
        ),
        codebook_variance_min=variances.min().item(),
        codebook_variance_mean=variances.mean().item(),
        codebook_variance_max=variances.max().item(),
        mutual_information_x_k_nats=mutual_information.item(),
        aggregate_posterior_prior_kl_nats=(
            aggregate_posterior_prior_kl.item()
        ),
    )
