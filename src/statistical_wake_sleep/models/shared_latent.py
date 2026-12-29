"""Shared spatial Gaussian latent prior and recognition context."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class SharedLatentContext:
    """Deterministic encoder features and parameters of q_phi(u | x).

    The feature map uses channels-first layout (B, D, H, W). The shared
    Gaussian mean and diagonal variance use channel-last layout (B, H, W, D).
    """

    features: Tensor
    mean: Tensor
    variance: Tensor


def sample_diagonal_normal(
    mean: Tensor,
    variance: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Reparameterize a diagonal Gaussian using its variance."""
    if mean.shape != variance.shape:
        raise ValueError("mean and variance must have identical shapes.")
    if not torch.is_floating_point(mean) or not torch.is_floating_point(variance):
        raise TypeError("mean and variance must be floating-point tensors.")
    if torch.any(variance <= 0):
        raise ValueError("variance must be strictly positive.")
    noise = torch.randn(
        mean.shape,
        dtype=mean.dtype,
        device=mean.device,
        generator=generator,
    )
    return mean + torch.sqrt(variance) * noise


def diagonal_normal_log_prob(
    value: Tensor,
    mean: Tensor,
    variance: Tensor,
) -> Tensor:
    """Evaluate elementwise diagonal-Gaussian log densities."""
    if value.shape != mean.shape or mean.shape != variance.shape:
        raise ValueError("value, mean, and variance must have identical shapes.")
    if not torch.is_floating_point(value):
        raise TypeError("value must be a floating-point tensor.")
    if torch.any(variance <= 0):
        raise ValueError("variance must be strictly positive.")
    return -0.5 * (
        math.log(2.0 * math.pi)
        + torch.log(variance)
        + (value - mean).square() / variance
    )


class StandardNormalSpatialPrior(nn.Module):
    """Fixed iid standard-normal prior over a channel-last spatial latent map."""

    def __init__(
        self,
        grid_shape: tuple[int, int],
        latent_dim: int,
    ) -> None:
        super().__init__()
        if (
            not isinstance(grid_shape, tuple)
            or len(grid_shape) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                for value in grid_shape
            )
        ):
            raise ValueError("grid_shape must contain two positive integers.")
        if isinstance(latent_dim, bool) or not isinstance(latent_dim, int) or latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer.")
        self.grid_shape = grid_shape
        self.latent_dim = latent_dim

    def sample(
        self,
        num_samples: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw samples with shape (B, H, W, D)."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            raise TypeError("num_samples must be an integer.")
        if num_samples < 0:
            raise ValueError("num_samples must be nonnegative.")
        return torch.randn(
            (num_samples, *self.grid_shape, self.latent_dim),
            device=device,
            dtype=dtype,
            generator=generator,
        )

    def log_prob(self, shared_latents: Tensor) -> Tensor:
        """Evaluate log p(u), returning one joint density per observation."""
        expected_tail = (*self.grid_shape, self.latent_dim)
        if shared_latents.ndim != 4 or tuple(shared_latents.shape[1:]) != expected_tail:
            raise ValueError(
                "shared_latents must have shape (batch, "
                f"{self.grid_shape[0]}, {self.grid_shape[1]}, {self.latent_dim})."
            )
        return diagonal_normal_log_prob(
            shared_latents,
            torch.zeros_like(shared_latents),
            torch.ones_like(shared_latents),
        ).sum(dim=(-3, -2, -1))
