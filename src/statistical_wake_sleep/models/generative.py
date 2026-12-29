
"""Complete generative model with a statistical Gaussian-mixture codebook."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .codebook import StatisticalCodebook
from .decoder import BernoulliDecoder, DecoderArchitecture
from .discretized_logistic_decoder import DiscretizedLogisticMixtureDecoder
from .image_geometry import (
    ImageShape,
    resolve_image_shape,
    resolve_spatial_grid_shape,
    spatial_grid_shape,
)
from .networks import ActivationName, BiasInitName, WeightInitName
from .pixelcnn_prior import PixelCNNCategoricalPrior
from .shared_latent import StandardNormalSpatialPrior

ObservationModel = Literal["bernoulli", "discretized_logistic"]


class GenerativeModel(nn.Module):
    """Generative model for p(u,k,z,x).

    Without a shared latent the model is p_pi(k) p_eta(z|k) p_theta(x|z).
    With one, it is p_omega(u) p_pi(k|u) p_eta(z|k) p_theta(x|z,u).
    """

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
        categorical_prior: str | None = None,
        prior_hidden_channels: int = 32,
        prior_layers: int = 5,
        image_shape: ImageShape | None = None,
        observation_model: ObservationModel = "bernoulli",
        decoder_num_mixtures: int = 5,
        decoder_conv_layers: int = 1,
        spatial_grid_size: int | None = None,
        decoder_conv_channels: tuple[int, ...] | None = None,
        decoder_convs_per_scale: int = 1,
        decoder_conv_kernel_size: int = 3,
        decoder_upsampling_mode: str = "nearest",
        shared_latent: bool = False,
        pixelcnn_condition_on_shared_latents: bool = True,
        shared_conditioning_layers: int = 4,
    ) -> None:
        super().__init__()

        if codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if not isinstance(shared_latent, bool):
            raise TypeError("shared_latent must be a boolean.")
        if not isinstance(pixelcnn_condition_on_shared_latents, bool):
            raise TypeError(
                "pixelcnn_condition_on_shared_latents must be a boolean."
            )
        if (
            isinstance(shared_conditioning_layers, bool)
            or not isinstance(shared_conditioning_layers, int)
            or shared_conditioning_layers <= 0
        ):
            raise ValueError("shared_conditioning_layers must be a positive integer.")
        if shared_latent and codebook_structure != "spatial":
            raise ValueError("A shared latent requires a spatial codebook.")
        if observation_model not in {"bernoulli", "discretized_logistic"}:
            raise ValueError(
                "observation_model must be bernoulli or discretized_logistic."
            )
        if (
            observation_model == "discretized_logistic"
            and decoder_architecture != "conv"
        ):
            raise ValueError(
                "The discretized logistic observation model requires "
                "a convolutional decoder."
            )
        if codebook_structure == "spatial" and decoder_architecture != "conv":
            raise ValueError("A spatial codebook requires the convolutional decoder.")

        resolved_image_shape = (
            resolve_image_shape(image_shape, observation_dim)
            if decoder_architecture == "conv"
            else None
        )
        if codebook_structure != "spatial" and spatial_grid_size is not None:
            raise ValueError(
                "spatial_grid_size can only be set for a spatial codebook."
            )
        grid_shape = (
            resolve_spatial_grid_shape(resolved_image_shape, spatial_grid_size)
            if resolved_image_shape is not None and codebook_structure == "spatial"
            else (
                spatial_grid_shape(resolved_image_shape)
                if resolved_image_shape is not None
                else None
            )
        )

        resolved_prior = categorical_prior or (
            "learned" if learnable_prior else "uniform"
        )
        if resolved_prior not in {"learned", "uniform", "pixelcnn"}:
            raise ValueError("categorical_prior must be learned, uniform, or pixelcnn.")
        if resolved_prior == "pixelcnn" and codebook_structure != "spatial":
            raise ValueError(
                "The PixelCNN categorical prior requires spatial codebook structure."
            )
        if shared_latent and resolved_prior != "pixelcnn":
            raise ValueError(
                "The shared spatial latent currently requires the PixelCNN categorical prior."
            )

        self.codebook_structure = codebook_structure
        self.categorical_prior = resolved_prior
        self.shared_latent_enabled = shared_latent
        self.pixelcnn_condition_on_shared_latents = (
            shared_latent and pixelcnn_condition_on_shared_latents
        )
        self.shared_conditioning_layers = shared_conditioning_layers
        self.image_shape = resolved_image_shape
        self.spatial_grid_shape = (
            grid_shape if codebook_structure == "spatial" else None
        )
        self.num_latent_positions = (
            grid_shape[0] * grid_shape[1]
            if codebook_structure == "spatial" and grid_shape is not None
            else 1
        )

        self.codebook = StatisticalCodebook(
            num_components=num_components,
            latent_dim=latent_dim,
            variance_floor=codebook_variance_floor,
            initial_variance=codebook_initial_variance,
            learnable_prior=resolved_prior == "learned",
        )
        self.shared_latent_prior = (
            StandardNormalSpatialPrior(grid_shape, latent_dim)
            if shared_latent
            else None
        )
        self.spatial_prior = (
            PixelCNNCategoricalPrior(
                num_components=num_components,
                hidden_channels=prior_hidden_channels,
                num_layers=prior_layers,
                grid_shape=grid_shape,
                condition_on_shared_latents=(
                    self.pixelcnn_condition_on_shared_latents
                ),
                shared_latent_dim=latent_dim if self.pixelcnn_condition_on_shared_latents else None,
                conditioning_layers=shared_conditioning_layers,
            )
            if resolved_prior == "pixelcnn"
            else None
        )

        decoder_arguments = {
            "latent_dim": latent_dim,
            "observation_dim": observation_dim,
            "codebook_structure": codebook_structure,
            "activation": decoder_activation,
            "weight_init": decoder_weight_init,
            "bias_init": decoder_bias_init,
            "bias_value": decoder_bias_value,
            "output_weight_init": decoder_output_weight_init,
            "output_bias_init": decoder_output_bias_init,
            "output_bias_value": decoder_output_bias_value,
            "negative_slope": decoder_negative_slope,
            "conv_layers": decoder_conv_layers,
            "spatial_grid_size": spatial_grid_size,
            "conv_channels": decoder_conv_channels,
            "convs_per_scale": decoder_convs_per_scale,
            "conv_kernel_size": decoder_conv_kernel_size,
            "upsampling_mode": decoder_upsampling_mode,
            "shared_latent": shared_latent,
        }
        if observation_model == "bernoulli":
            self.decoder = BernoulliDecoder(
                hidden_dims=decoder_hidden_dims,
                architecture=decoder_architecture,
                image_shape=resolved_image_shape,
                **decoder_arguments,
            )
        else:
            if resolved_image_shape is None:
                raise ValueError(
                    "The discretized logistic decoder requires an "
                    "explicit RGB image shape."
                )
            self.decoder = DiscretizedLogisticMixtureDecoder(
                image_shape=resolved_image_shape,
                num_mixtures=decoder_num_mixtures,
                **decoder_arguments,
            )

        self.observation_model = observation_model
        self.decoder_num_mixtures = (
            decoder_num_mixtures
            if observation_model == "discretized_logistic"
            else None
        )

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim

    def forward(
        self,
        z: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the decoder output parameters for p_theta(x | z,u)."""
        return self.decoder(z, shared_latents)

    def log_joint_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return the three contributions to the joint log density.

        Returns:
            A tuple containing log p_pi(k), log p_eta(z | k),
            and log p_theta(x | z), each with shape matching the
            leading sample dimensions.
        """
        if self.shared_latent_enabled:
            if shared_latents is None:
                raise ValueError("shared_latents are required by this generative model.")
            shared_prior_log_prob = self.shared_latent_prior.log_prob(shared_latents)
        else:
            if shared_latents is not None:
                raise ValueError(
                    "shared_latents were supplied to a model without shared-latent support."
                )
            shared_prior_log_prob = None

        log_prior = self.log_categorical_prior(
            component_indices,
            shared_latents=shared_latents,
        )
        log_codebook = self.codebook.log_prob_given_component(
            z,
            component_indices,
        )
        if self.codebook_structure == "spatial":
            log_codebook = log_codebook.sum(dim=-1)
        log_observation = self.decoder.log_prob(
            x,
            z,
            shared_latents,
        )

        if shared_prior_log_prob is not None:
            return (
                shared_prior_log_prob,
                log_prior,
                log_codebook,
                log_observation,
            )
        return log_prior, log_codebook, log_observation

    def log_joint(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the complete generative joint log density."""
        terms = self.log_joint_terms(
            x,
            z,
            component_indices,
            shared_latents,
        )

        return sum(terms)

    def sample_joint_latents(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Sample shared u, categorical assignments k, and codebook latents z."""
        shared_latents = None
        if self.shared_latent_prior is not None:
            shared_latents = self.shared_latent_prior.sample(
                num_samples,
                device=self.codebook.means.device,
                dtype=self.codebook.means.dtype,
                generator=generator,
            )
        component_indices = self.sample_component_indices(
            num_samples,
            shared_latents,
            generator=generator,
        )
        latent_vectors = self.codebook.sample_given_components(
            component_indices,
            generator=generator,
        )
        return shared_latents, component_indices, latent_vectors

    def sample_latents(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample categorical assignments and codebook latents.

        Shared-latent models must use sample_joint_latents so u is not
        silently discarded.
        """
        if self.shared_latent_enabled:
            raise RuntimeError(
                "sample_latents() cannot discard the shared latent; "
                "use sample_joint_latents()."
            )
        _, component_indices, latent_vectors = self.sample_joint_latents(
            num_samples,
            generator=generator,
        )
        return component_indices, latent_vectors

    def log_categorical_prior(
        self,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the categorical joint log probability for each sample."""
        if self.spatial_prior is not None:
            conditioning_latents = (
                shared_latents
                if self.pixelcnn_condition_on_shared_latents
                else None
            )
            return self.spatial_prior.log_prob(
                component_indices,
                conditioning_latents,
            )

        log_prior = self.codebook.log_prior(component_indices)
        if self.codebook_structure == "spatial":
            return log_prior.sum(dim=-1)
        return log_prior

    @torch.no_grad()
    def sample_component_indices(
        self,
        num_samples: int,
        shared_latents: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample global or spatial categorical assignments from the prior."""
        if self.spatial_prior is not None:
            conditioning_latents = (
                shared_latents
                if self.pixelcnn_condition_on_shared_latents
                else None
            )
            if conditioning_latents is None:
                return self.spatial_prior.sample(
                    num_samples,
                    generator=generator,
                )
            return self.spatial_prior.sample(
                num_samples,
                conditioning_latents,
                generator=generator,
            )
        if self.codebook_structure == "spatial":
            return self.codebook.sample_components(
                num_samples * self.num_latent_positions,
                generator=generator,
            ).reshape(num_samples, self.num_latent_positions)
        return self.codebook.sample_components(
            num_samples,
            generator=generator,
        )

    def sample_observations_with_latents(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate the complete latent tuple (u, k, z) and observation x."""
        shared_latents, component_indices, latent_vectors = (
            self.sample_joint_latents(
                num_samples,
                generator=generator,
            )
        )
        observations = self.decoder.sample(
            latent_vectors,
            shared_latents,
            generator=generator,
        )
        return shared_latents, component_indices, latent_vectors, observations

    def sample_observations(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate (k,z,x) for models without a shared latent.

        Shared-latent models must use sample_observations_with_latents so the
        generated shared field is available to subsequent density evaluation.
        """
        if self.shared_latent_enabled:
            raise RuntimeError(
                "sample_observations() cannot discard the shared latent; "
                "use sample_observations_with_latents()."
            )
        _, component_indices, latent_vectors, observations = (
            self.sample_observations_with_latents(
                num_samples,
                generator=generator,
            )
        )
        return component_indices, latent_vectors, observations
