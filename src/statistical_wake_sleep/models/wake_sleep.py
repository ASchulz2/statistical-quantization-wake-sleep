"""Combined generative and recognition model for Wake-Sleep learning."""

from __future__ import annotations

import torch
from torch import nn

from .generative import GenerativeModel
from .recognition import RecognitionModel


class WakeSleepModel(nn.Module):
    """Own the generative model and recognition model.

    The generative model represents

        p(x, z, k) = p_pi(k) p_eta(z | k) p_theta(x | z),

    while the recognition model represents

        q_phi(k, z | x) = q_phi(k | x) q_phi(z | x, k).

    The two parameter groups remain independent. Gradient ownership and
    detachment are handled by the corresponding training objectives.
    """

    def __init__(
        self,
        num_components: int = 32,
        latent_dim: int = 2,
        observation_dim: int = 784,
        codebook_variance_floor: float = 1e-4,
        codebook_initial_variance: float = 1.0,
        recognition_variance_floor: float = 1e-4,
        recognition_initial_variance: float = 1.0,
        decoder_hidden_dims: tuple[int, ...] = (256, 512),
        recognition_hidden_dims: tuple[int, ...] = (512, 256),
        learnable_prior: bool = True,
    ) -> None:
        super().__init__()

        self.generative = GenerativeModel(
            num_components=num_components,
            latent_dim=latent_dim,
            observation_dim=observation_dim,
            codebook_variance_floor=codebook_variance_floor,
            codebook_initial_variance=codebook_initial_variance,
            decoder_hidden_dims=decoder_hidden_dims,
            learnable_prior=learnable_prior,
        )

        self.recognition = RecognitionModel(
            observation_dim=observation_dim,
            num_components=num_components,
            latent_dim=latent_dim,
            hidden_dims=recognition_hidden_dims,
            variance_floor=recognition_variance_floor,
            initial_variance=recognition_initial_variance,
        )

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim

    def sample_posterior(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample component indices and latents from q_phi(k, z | x)."""
        return self.recognition.sample(x, generator=generator)

    def sample_prior(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (k, z, x) from the generative model."""
        return self.generative.sample_observations(
            num_samples,
            generator=generator,
        )

    def log_joint_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return log p_pi(k), log p_eta(z | k), and log p_theta(x | z)."""
        return self.generative.log_joint_terms(x, z, component_indices)

    def log_joint(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate log p(x, z, k)."""
        return self.generative.log_joint(x, z, component_indices)

    def log_posterior_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return log q_phi(k | x) and log q_phi(z | x, k)."""
        log_component = self.recognition.log_prob_component(
            x,
            component_indices,
        )
        log_latent = self.recognition.log_prob_given_component(
            x,
            z,
            component_indices,
        )

        return log_component, log_latent

    def log_posterior(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate log q_phi(k, z | x)."""
        terms = self.log_posterior_terms(x, z, component_indices)
        return sum(terms)

    def generative_parameters(self):
        """Iterate over generative parameters (theta, eta, pi)."""
        return self.generative.parameters()

    def recognition_parameters(self):
        """Iterate over recognition parameters (phi)."""
        return self.recognition.parameters()