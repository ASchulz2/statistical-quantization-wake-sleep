
"""Complete generative model with a statistical Gaussian-mixture codebook."""

from __future__ import annotations

import torch
from torch import nn

from .codebook import StatisticalCodebook
from .decoder import BernoulliDecoder, DecoderArchitecture
from .networks import ActivationName, BiasInitName, WeightInitName


class GenerativeModel(nn.Module):
    """Generative model p(x, z, k) = p(k) p(z | k) p(x | z)."""

    def __init__(
        self,
        num_components: int,
        latent_dim: int,
        observation_dim: int = 784,
        codebook_variance_floor: float = 1e-4,
        codebook_initial_variance: float = 1.0,
        decoder_hidden_dims: tuple[int, ...] = (256, 512),
        learnable_prior: bool = True,
        decoder_activation: ActivationName = "relu",
        decoder_weight_init: WeightInitName = "default",
        decoder_bias_init: BiasInitName = "default",
        decoder_bias_value: float = 0.0,
        decoder_output_weight_init: WeightInitName = "default",
        decoder_output_bias_init: BiasInitName = "default",
        decoder_output_bias_value: float = 0.0,
        decoder_negative_slope: float = 0.01,
        decoder_architecture: DecoderArchitecture = "mlp",
        codebook_structure: str = "global",
    ) -> None:
        super().__init__()

        if codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if codebook_structure == "spatial" and num_components != 49:
            raise ValueError("The 7 x 7 spatial latent grid requires 49 codebook components.")

        self.codebook_structure = codebook_structure
        self.num_latent_positions = 49 if codebook_structure == "spatial" else 1

        self.codebook = StatisticalCodebook(
            num_components=num_components,
            latent_dim=latent_dim,
            variance_floor=codebook_variance_floor,
            initial_variance=codebook_initial_variance,
            learnable_prior=learnable_prior,
        )

        self.decoder = BernoulliDecoder(
            latent_dim=latent_dim,
            observation_dim=observation_dim,
            hidden_dims=decoder_hidden_dims,
            architecture=decoder_architecture,
            codebook_structure=codebook_structure,
            activation=decoder_activation,
            weight_init=decoder_weight_init,
            bias_init=decoder_bias_init,
            bias_value=decoder_bias_value,
            output_weight_init=decoder_output_weight_init,
            output_bias_init=decoder_output_bias_init,
            output_bias_value=decoder_output_bias_value,
            negative_slope=decoder_negative_slope,
        )

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return decoder logits for p_theta(x | z)."""
        return self.decoder(z)

    def log_joint_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the three contributions to the joint log density.

        Returns:
            A tuple containing log p_pi(k), log p_eta(z | k),
            and log p_theta(x | z), each with shape matching the
            leading sample dimensions.
        """
        log_prior = self.codebook.log_prior(component_indices)
        log_codebook = self.codebook.log_prob_given_component(
            z,
            component_indices,
        )
        if self.codebook_structure == "spatial":
            log_prior = log_prior.sum(dim=-1)
            log_codebook = log_codebook.sum(dim=-1)
        log_observation = self.decoder.log_prob(x, z)

        return log_prior, log_codebook, log_observation

    def log_joint(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate log p(x, z, k)."""
        terms = self.log_joint_terms(x, z, component_indices)

        return sum(terms)

    def sample_latents(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample k and z from the categorical prior and codebook."""
        if self.codebook_structure == "spatial":
            component_indices, latent_vectors = self.codebook.sample(
                num_samples * self.num_latent_positions,
                generator=generator,
            )
            return (
                component_indices.reshape(num_samples, self.num_latent_positions),
                latent_vectors.reshape(
                    num_samples, self.num_latent_positions, self.latent_dim
                ),
            )

        return self.codebook.sample(
            num_samples,
            generator=generator,
        )

    def sample_observations(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate samples (k, z, x) from the complete generative model."""
        component_indices, latent_vectors = self.sample_latents(
            num_samples,
            generator=generator,
        )

        observations = self.decoder.sample(
            latent_vectors,
            generator=generator,
        )

        return component_indices, latent_vectors, observations
