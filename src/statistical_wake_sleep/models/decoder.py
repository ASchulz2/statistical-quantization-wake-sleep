
"""Bernoulli observation model for the generative decoder."""

import torch
from torch import nn
from torch.distributions import Bernoulli


class BernoulliDecoder(nn.Module):
    """MLP decoder defining p_theta(x | z) with Bernoulli observations."""

    def __init__(
        self,
        latent_dim: int,
        observation_dim: int = 784,
        hidden_dims: tuple[int, ...] = (256, 512),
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
        for in_features, out_features in zip(
            dimensions[:-1],
            dimensions[1:],
            strict=True,
        ):
            layers.append(nn.Linear(in_features, out_features))
            if out_features != observation_dim:
                layers.append(nn.ReLU())

        self.network = nn.Sequential(*layers)
        self.latent_dim = latent_dim
        self.observation_dim = observation_dim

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
