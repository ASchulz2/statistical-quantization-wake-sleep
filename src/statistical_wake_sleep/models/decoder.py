
"""Bernoulli observation model for the generative decoder."""

import math

import torch
from torch import nn
from torch.distributions import Bernoulli

from .networks import (
    ActivationName,
    BiasInitName,
    WeightInitName,
    create_activation,
    initialize_linear_layer,
)


class BernoulliDecoder(nn.Module):
    """MLP decoder defining p_theta(x | z) with Bernoulli observations."""

    def __init__(
        self,
        latent_dim: int,
        observation_dim: int = 784,
        hidden_dims: tuple[int, ...] = (256, 512),
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        output_weight_init: WeightInitName = "default",
        output_bias_init: BiasInitName = "default",
        output_bias_value: float = 0.0,
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()

        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")

        dimensions = (latent_dim, *hidden_dims, observation_dim)

        layers: list[nn.Module] = []

        for index, (in_features, out_features) in enumerate(
            zip(
                dimensions[:-1],
                dimensions[1:],
                strict=True,
            )
        ):
            linear = nn.Linear(in_features, out_features)
            is_output_layer = index == len(dimensions) - 2

            if is_output_layer:
                initialize_linear_layer(
                    linear,
                    activation="identity",
                    weight_init=output_weight_init,
                    bias_init=output_bias_init,
                    bias_value=output_bias_value,
                )
                layers.append(linear)
            else:
                initialize_linear_layer(
                    linear,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )

                layers.append(linear)
                layers.append(
                    create_activation(
                        activation,
                        negative_slope=negative_slope,
                    )
                )

        self.network = nn.Sequential(*layers)
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim

    @torch.no_grad()
    def initialize_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
        output_weight_std: float = 1e-3,
    ) -> None:
        """Initialize decoder output to empirical Bernoulli pixel means.

        The final-layer bias is set to the clipped logit of the empirical
        pixel frequencies. Small nonzero output weights retain a weak
        dependence on the latent representation.
        """
        if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be finite and between 0 and 0.5.")

        if (
            not math.isfinite(output_weight_std)
            or output_weight_std <= 0.0
        ):
            raise ValueError("output_weight_std must be finite and positive.")

        pixel_means = torch.as_tensor(
            pixel_means,
            dtype=self.network[-1].bias.dtype,
            device=self.network[-1].bias.device,
        )

        if pixel_means.shape != (self.observation_dim,):
            raise ValueError(
                f"Expected pixel means with shape ({self.observation_dim},), "
                f"received {tuple(pixel_means.shape)}."
            )

        if not torch.isfinite(pixel_means).all():
            raise ValueError("pixel_means must contain only finite values.")

        if torch.any((pixel_means < 0.0) | (pixel_means > 1.0)):
            raise ValueError("pixel_means must lie in the interval [0, 1].")

        output_layer = self.network[-1]
        if not isinstance(output_layer, nn.Linear):
            raise RuntimeError("The decoder output layer must be linear.")

        clipped_means = pixel_means.clamp(
            min=epsilon,
            max=1.0 - epsilon,
        )

        output_layer.weight.normal_(
            mean=0.0,
            std=output_weight_std,
        )
        output_layer.bias.copy_(torch.logit(clipped_means))

    @torch.no_grad()
    def initialize_output_bias_from_pixel_means(
        self,
        pixel_means: torch.Tensor,
        *,
        epsilon: float = 1e-4,
    ) -> None:
        """Initialize only the Bernoulli output bias from empirical pixel means."""
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be in (0, 0.5).")

        output_layer = self.network[-1]

        if not isinstance(output_layer, nn.Linear):
            raise TypeError("The decoder output layer must be nn.Linear.")

        if output_layer.bias is None:
            raise ValueError("The decoder output layer must have a bias.")

        if pixel_means.ndim != 1:
            raise ValueError("pixel_means must be a one-dimensional tensor.")

        if pixel_means.numel() != output_layer.out_features:
            raise ValueError(
                "pixel_means must match the decoder output dimension."
            )

        if not torch.isfinite(pixel_means).all():
            raise ValueError("pixel_means must contain only finite values.")

        if torch.any((pixel_means < 0.0) | (pixel_means > 1.0)):
            raise ValueError("pixel_means must lie in [0, 1].")

        means = pixel_means.to(
            device=output_layer.bias.device,
            dtype=output_layer.bias.dtype,
        )

        output_layer.bias.copy_(
            torch.logit(means.clamp(epsilon, 1.0 - epsilon))
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return Bernoulli logits for the observation distribution."""
        if z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Expected latent dimension {self.latent_dim}, "
                f"received {z.shape[-1]}."
            )

        return self.network(z)

    def distribution(self, z: torch.Tensor) -> Bernoulli:
        """Construct p_theta(x | z)."""
        return Bernoulli(logits=self.forward(z))

    def log_prob(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate log p_theta(x | z), summing over observation dimensions."""
        logits = self.forward(z)

        if x.shape != logits.shape:
            raise ValueError(
                f"Expected observation shape {tuple(logits.shape)}, "
                f"received {tuple(x.shape)}."
            )

        return Bernoulli(logits=logits).log_prob(x).sum(dim=-1)

    def sample(
        self,
        z: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate Bernoulli observations conditioned on z."""
        probabilities = self.distribution(z).probs

        return torch.bernoulli(
            probabilities,
            generator=generator,
        )
