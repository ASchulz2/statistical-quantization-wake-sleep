"""Combined generative and recognition model for Wake-Sleep learning."""

from __future__ import annotations

import torch
from torch import nn

from .decoder import DecoderArchitecture
from .generative import GenerativeModel, ObservationModel
from .image_geometry import ImageShape
from .networks import (
    ActivationName,
    ArchitectureName,
    BiasInitName,
    WeightInitName,
)
from .recognition import RecognitionModel


class WakeSleepModel(nn.Module):
    """Own the generative model and recognition model.

    Without a shared latent, the model represents

        p(x,z,k) = p_pi(k) p_eta(z|k) p_theta(x|z)
        q(k,z|x) = q_phi(k|x) q_phi(z|x,k).

    With a shared spatial latent, it represents

        p(u,k,z,x) = p_omega(u) p_pi(k|u) p_eta(z|k) p_theta(x|z,u)
        q(u,k,z|x) = q_phi(u|x) product_s q_phi(k_s|x,u) q_phi(z_s|x,u,k_s).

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
        recognition_architecture: ArchitectureName = "mlp",
        learnable_prior: bool = True,
        # Recognition network
        recognition_activation: ActivationName = "relu",
        recognition_weight_init: WeightInitName = "default",
        recognition_bias_init: BiasInitName = "default",
        recognition_bias_value: float = 0.0,
        recognition_head_weight_init: WeightInitName = "default",
        recognition_head_bias_init: BiasInitName = "default",
        recognition_head_bias_value: float = 0.0,
        recognition_negative_slope: float = 0.01,

        # Generative decoder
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
        recognition_conv_layers: int = 2,
        decoder_conv_layers: int = 1,
        spatial_grid_size: int | None = None,
        recognition_conv_channels: tuple[int, ...] | None = None,
        decoder_conv_channels: tuple[int, ...] | None = None,
        recognition_convs_per_scale: int = 1,
        recognition_conv_kernel_size: int = 3,
        recognition_downsampling_mode: str = "strided_conv",
        decoder_convs_per_scale: int = 1,
        decoder_conv_kernel_size: int = 3,
        decoder_upsampling_mode: str = "nearest",
        shared_latent: bool = False,
        pixelcnn_condition_on_shared_latents: bool = True,
        shared_conditioning_layers: int = 4,
    ) -> None:
        super().__init__()

        self.generative = GenerativeModel(
            num_components=num_components,
            latent_dim=latent_dim,
            observation_dim=observation_dim,
            codebook_variance_floor=codebook_variance_floor,
            codebook_initial_variance=codebook_initial_variance,
            decoder_hidden_dims=decoder_hidden_dims,
            decoder_architecture=decoder_architecture,
            codebook_structure=codebook_structure,
            categorical_prior=categorical_prior,
            prior_hidden_channels=prior_hidden_channels,
            prior_layers=prior_layers,
            image_shape=image_shape,
            observation_model=observation_model,
            decoder_num_mixtures=decoder_num_mixtures,
            decoder_conv_layers=decoder_conv_layers,
            spatial_grid_size=spatial_grid_size,
            decoder_conv_channels=decoder_conv_channels,
            decoder_convs_per_scale=decoder_convs_per_scale,
            decoder_conv_kernel_size=decoder_conv_kernel_size,
            decoder_upsampling_mode=decoder_upsampling_mode,
            shared_latent=shared_latent,
            pixelcnn_condition_on_shared_latents=(
                pixelcnn_condition_on_shared_latents
            ),
            shared_conditioning_layers=shared_conditioning_layers,
            learnable_prior=learnable_prior,
            decoder_activation=decoder_activation,
            decoder_weight_init=decoder_weight_init,
            decoder_bias_init=decoder_bias_init,
            decoder_bias_value=decoder_bias_value,
            decoder_output_weight_init=decoder_output_weight_init,
            decoder_output_bias_init=decoder_output_bias_init,
            decoder_output_bias_value=decoder_output_bias_value,
            decoder_negative_slope=decoder_negative_slope,
        )

        self.recognition = RecognitionModel(
            observation_dim=observation_dim,
            num_components=num_components,
            latent_dim=latent_dim,
            hidden_dims=recognition_hidden_dims,
            architecture=recognition_architecture,
            codebook_structure=codebook_structure,
            variance_floor=recognition_variance_floor,
            initial_variance=recognition_initial_variance,
            activation=recognition_activation,
            weight_init=recognition_weight_init,
            bias_init=recognition_bias_init,
            bias_value=recognition_bias_value,
            head_weight_init=recognition_head_weight_init,
            head_bias_init=recognition_head_bias_init,
            head_bias_value=recognition_head_bias_value,
            negative_slope=recognition_negative_slope,
            image_shape=image_shape,
            conv_layers=recognition_conv_layers,
            spatial_grid_size=spatial_grid_size,
            conv_channels=recognition_conv_channels,
            convs_per_scale=recognition_convs_per_scale,
            conv_kernel_size=recognition_conv_kernel_size,
            downsampling_mode=recognition_downsampling_mode,
            shared_latent=shared_latent,
            shared_conditioning_layers=shared_conditioning_layers,
        )

        if codebook_structure == "spatial":
            recognition_channels = getattr(
                self.recognition.encoder,
                "output_channels",
                None,
            )
            decoder_pyramid = getattr(
                self.generative.decoder,
                "spatial_pyramid",
                None,
            )
            decoder_input_channels = (
                decoder_pyramid.projection.in_channels
                if decoder_pyramid is not None
                else None
            )
            if recognition_channels != latent_dim:
                raise ValueError(
                    "For a spatial codebook, latent_dim must equal the "
                    "recognition bottleneck output channels: "
                    f"expected {recognition_channels}, received {latent_dim}."
                )
            expected_decoder_input_channels = latent_dim * (
                2 if shared_latent else 1
            )
            if decoder_input_channels != expected_decoder_input_channels:
                raise ValueError(
                    "For a spatial codebook, the decoder projection input "
                    "channels must equal latent_dim or 2 * latent_dim when "
                    "shared latents are enabled: "
                    f"expected {expected_decoder_input_channels}, "
                    f"received {decoder_input_channels}."
                )

        self.num_components = num_components
        self.latent_dim = latent_dim
        self.shared_latent_enabled = shared_latent
        self.pixelcnn_condition_on_shared_latents = (
            shared_latent and pixelcnn_condition_on_shared_latents
        )
        self.shared_conditioning_layers = shared_conditioning_layers
        self.observation_dim = observation_dim
        self.image_shape = self.generative.image_shape
        self.spatial_grid_shape = self.generative.spatial_grid_shape
        self.codebook_structure = codebook_structure
        self.categorical_prior = self.generative.categorical_prior
        self.observation_model = self.generative.observation_model
        self.decoder_num_mixtures = self.generative.decoder_num_mixtures
        self.num_latent_positions = (
            self.generative.num_latent_positions
        )

    def sample_posterior(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (k,z) for models without a shared latent."""
        if self.shared_latent_enabled:
            raise RuntimeError(
                "sample_posterior() cannot discard the shared latent; "
                "use sample_posterior_joint()."
            )
        return self.recognition.sample(x, generator=generator)

    def sample_posterior_joint(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (u, k, z) from the recognition model."""
        if not self.shared_latent_enabled:
            raise RuntimeError(
                "sample_posterior_joint requires shared_latent=True."
            )
        return self.recognition.sample_joint(x, generator=generator)

    def sample_prior_joint(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (u, k, z, x) from the complete generative model."""
        return self.generative.sample_observations_with_latents(
            num_samples,
            generator=generator,
        )

    def sample_prior(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (k,z,x) for models without a shared latent."""
        if self.shared_latent_enabled:
            raise RuntimeError(
                "sample_prior() cannot discard the shared latent; "
                "use sample_prior_joint()."
            )
        return self.generative.sample_observations(
            num_samples,
            generator=generator,
        )

    def log_joint_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return all generative log-density terms for the supplied latents."""
        return self.generative.log_joint_terms(
            x,
            z,
            component_indices,
            shared_latents,
        )

    def log_joint(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the complete generative joint density."""
        return self.generative.log_joint(
            x,
            z,
            component_indices,
            shared_latents,
        )

    def log_posterior_terms(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the conditional categorical and Gaussian posterior terms.

        Shared-latent models require the corresponding sampled u field. Use
        log_posterior_joint_terms to include log q_phi(u | x) as well.
        """
        if self.shared_latent_enabled and shared_latents is None:
            raise ValueError(
                "shared_latents are required to evaluate the conditional posterior."
            )
        posterior_parameters = (
            self.recognition(
                x,
                shared_latents=shared_latents,
            )
            if self.shared_latent_enabled
            else self.recognition(x)
        )

        log_component = self.recognition.log_prob_component(
            x,
            component_indices,
            posterior_parameters=posterior_parameters,
        )

        log_latent = self.recognition.log_prob_given_component(
            x,
            z,
            component_indices,
            posterior_parameters=posterior_parameters,
        )

        return log_component, log_latent

    def log_posterior_joint_terms(
        self,
        x: torch.Tensor,
        shared_latents: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log q(u | x), log q(k | x,u), and log q(z | x,u,k)."""
        if not self.shared_latent_enabled:
            raise RuntimeError(
                "log_posterior_joint_terms requires shared_latent=True."
            )
        context = self.recognition.encode_shared_context(x)
        posterior_parameters = (
            self.recognition.conditional_parameters_from_context(
                context,
                shared_latents,
            )
        )
        log_shared = self.recognition.shared_log_prob_from_context(
            context,
            shared_latents,
        )
        log_component = self.recognition.log_prob_component(
            x,
            component_indices,
            posterior_parameters=posterior_parameters,
        )
        log_latent = self.recognition.log_prob_given_component(
            x,
            z,
            component_indices,
            posterior_parameters=posterior_parameters,
        )
        return log_shared, log_component, log_latent

    def log_posterior(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the full recognition joint log density."""
        if self.shared_latent_enabled:
            if shared_latents is None:
                raise ValueError(
                    "shared_latents are required to evaluate the joint posterior."
                )
            shared_log_prob, component_log_prob, latent_log_prob = (
                self.log_posterior_joint_terms(
                    x,
                    shared_latents,
                    z,
                    component_indices,
                )
            )
            return (
                shared_log_prob
                + component_log_prob.sum(dim=-1)
                + latent_log_prob.sum(dim=-1)
            )

        terms = self.log_posterior_terms(x, z, component_indices)
        log_posterior = sum(terms)
        if self.codebook_structure == "spatial":
            return log_posterior.sum(dim=-1)
        return log_posterior

    def generative_parameters(self):
        """Iterate over generative parameters (theta, eta, pi)."""
        return self.generative.parameters()

    def recognition_parameters(self):
        """Iterate over recognition parameters (phi)."""
        return self.recognition.parameters()
