"""Autoregressive convolutional prior over spatial component maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class _MaskedConv2d(nn.Conv2d):
    """Causal convolution for raster-ordered categorical grids."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        mask_type: str,
        kernel_size: int = 3,
    ) -> None:
        if mask_type not in {"A", "B"}:
            raise ValueError("mask_type must be 'A' or 'B'.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        mask = torch.ones_like(self.weight)
        center = kernel_size // 2

        # Raster order: all rows above, then columns to the left.
        mask[:, :, center + 1 :, :] = 0
        first_forbidden_column = center if mask_type == "A" else center + 1
        mask[:, :, center, first_forbidden_column:] = 0
        self.register_buffer("mask", mask)

    def forward(self, inputs: Tensor) -> Tensor:
        return F.conv2d(
            inputs,
            self.weight * self.mask,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class PixelCNNCategoricalPrior(nn.Module):
    """Autoregressive prior over row-major categorical component maps.

    It represents p(k) when unconditioned and p(k|u) when a shared spatial
    latent field is supplied. Causality is enforced only on categorical
    assignments: all positions of u are available to each prediction.
    Density evaluation uses parallel teacher forcing; sampling proceeds one
    categorical site at a time.
    """

    grid_size = 7
    num_positions = grid_size * grid_size

    def __init__(
        self,
        num_components: int,
        hidden_channels: int = 32,
        num_layers: int = 5,
        grid_shape: tuple[int, int] = (7, 7),
        condition_on_shared_latents: bool = False,
        shared_latent_dim: int | None = None,
        conditioning_layers: int = 4,
    ) -> None:
        super().__init__()

        if num_components <= 1:
            raise ValueError("num_components must be greater than one.")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if not isinstance(condition_on_shared_latents, bool):
            raise TypeError("condition_on_shared_latents must be a boolean.")
        if (
            isinstance(conditioning_layers, bool)
            or not isinstance(conditioning_layers, int)
            or conditioning_layers <= 0
        ):
            raise ValueError("conditioning_layers must be a positive integer.")
        if condition_on_shared_latents:
            if (
                isinstance(shared_latent_dim, bool)
                or not isinstance(shared_latent_dim, int)
                or shared_latent_dim <= 0
            ):
                raise ValueError(
                    "shared_latent_dim must be positive when conditioning is enabled."
                )
        elif shared_latent_dim is not None:
            raise ValueError(
                "shared_latent_dim is only valid when conditioning is enabled."
            )
        if (
            not isinstance(grid_shape, tuple)
            or len(grid_shape) != 2
            or any(
                isinstance(dimension, bool)
                or not isinstance(dimension, int)
                or dimension <= 0
                for dimension in grid_shape
            )
        ):
            raise ValueError("grid_shape must contain two positive integers.")

        self.num_components = num_components
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.grid_shape = grid_shape
        self.num_positions = grid_shape[0] * grid_shape[1]
        self.condition_on_shared_latents = condition_on_shared_latents
        self.shared_latent_dim = shared_latent_dim
        self.conditioning_layers = conditioning_layers

        self.input_conv = _MaskedConv2d(
            num_components,
            hidden_channels,
            mask_type="A",
        )
        self.hidden_convs = nn.ModuleList(
            _MaskedConv2d(
                hidden_channels,
                hidden_channels,
                mask_type="B",
            )
            for _ in range(num_layers)
        )
        self.output_conv = nn.Conv2d(
            hidden_channels,
            num_components,
            kernel_size=1,
        )

        if self.condition_on_shared_latents:
            conditioning_modules: list[nn.Module] = []
            in_channels = self.shared_latent_dim
            for _ in range(self.conditioning_layers):
                conditioning_modules.extend(
                    (
                        nn.Conv2d(
                            in_channels,
                            hidden_channels,
                            kernel_size=3,
                            padding=1,
                        ),
                        nn.SiLU(),
                    )
                )
                in_channels = hidden_channels
            self.conditioning_network = nn.Sequential(
                *conditioning_modules
            )

    def _normalize_indices(self, component_indices: Tensor) -> Tensor:
        if component_indices.ndim == 2:
            if component_indices.shape[1] != self.num_positions:
                raise ValueError(
                    "Flattened component maps must have shape "
                    f"(batch, {self.num_positions})."
                )
            component_indices = component_indices.reshape(-1, *self.grid_shape)
        elif (
            component_indices.ndim != 3
            or component_indices.shape[1:] != self.grid_shape
        ):
            raise ValueError(
                "Component maps must have shape "
                f"(batch, {self.grid_shape[0]}, {self.grid_shape[1]})."
            )

        if component_indices.shape[0] == 0:
            raise ValueError("At least one component map is required.")
        if component_indices.dtype != torch.long:
            raise TypeError("component_indices must use torch.long.")
        if torch.any(component_indices < 0) or torch.any(
            component_indices >= self.num_components
        ):
            raise ValueError("Component indices are outside the valid range.")

        return component_indices

    def forward(
        self,
        component_indices: Tensor,
        shared_latents: Tensor | None = None,
    ) -> Tensor:
        """Return logits with shape (batch, num_positions, num_components)."""
        indices = self._normalize_indices(component_indices)
        one_hot = F.one_hot(
            indices,
            num_classes=self.num_components,
        ).permute(0, 3, 1, 2).to(dtype=self.input_conv.weight.dtype)

        hidden = F.silu(self.input_conv(one_hot))
        for layer in self.hidden_convs:
            hidden = hidden + F.silu(layer(hidden))

        if self.condition_on_shared_latents:
            expected_shape = (
                indices.shape[0],
                *self.grid_shape,
                self.shared_latent_dim,
            )
            if (
                not isinstance(shared_latents, Tensor)
                or tuple(shared_latents.shape) != expected_shape
            ):
                received = (
                    tuple(shared_latents.shape)
                    if isinstance(shared_latents, Tensor)
                    else None
                )
                raise ValueError(
                    "shared_latents must have shape "
                    f"{expected_shape}; received {received}."
                )
            if shared_latents.device != hidden.device:
                raise ValueError("shared_latents and component maps must share a device.")
            if shared_latents.dtype != hidden.dtype:
                raise ValueError("shared_latents and component maps must share a dtype.")
            conditioning = self.conditioning_network(
                shared_latents.permute(0, 3, 1, 2)
            )
            hidden = hidden + conditioning
        elif shared_latents is not None:
            raise ValueError(
                "shared_latents were supplied to an unconditional PixelCNN prior."
            )

        logits = self.output_conv(hidden)
        return logits.flatten(start_dim=2).transpose(1, 2)

    def log_prob(
        self,
        component_indices: Tensor,
        shared_latents: Tensor | None = None,
    ) -> Tensor:
        """Evaluate the joint log probability, one value per component map."""
        indices = self._normalize_indices(component_indices).flatten(start_dim=1)
        log_probabilities = F.log_softmax(
            self.forward(indices, shared_latents),
            dim=-1,
        )
        selected = log_probabilities.gather(
            dim=-1,
            index=indices.unsqueeze(-1),
        ).squeeze(-1)
        return selected.sum(dim=-1)

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        shared_latents: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw component maps by ancestral raster-order sampling."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int):
            raise TypeError("num_samples must be an integer.")
        if num_samples < 0:
            raise ValueError("num_samples must be nonnegative.")

        device = self.input_conv.weight.device
        if num_samples == 0:
            return torch.empty(
                (0, self.num_positions),
                dtype=torch.long,
                device=device,
            )

        if self.condition_on_shared_latents:
            expected_shape = (
                num_samples,
                *self.grid_shape,
                self.shared_latent_dim,
            )
            if (
                not isinstance(shared_latents, Tensor)
                or tuple(shared_latents.shape) != expected_shape
            ):
                received = (
                    tuple(shared_latents.shape)
                    if isinstance(shared_latents, Tensor)
                    else None
                )
                raise ValueError(
                    "shared_latents must have shape "
                    f"{expected_shape}; received {received}."
                )
        elif shared_latents is not None:
            raise ValueError(
                "shared_latents were supplied to an unconditional PixelCNN prior."
            )

        indices = torch.zeros(
            (num_samples, self.num_positions),
            dtype=torch.long,
            device=device,
        )
        for position in range(self.num_positions):
            logits = self.forward(indices, shared_latents)
            probabilities = torch.softmax(logits[:, position, :], dim=-1)
            indices[:, position] = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=generator,
            ).squeeze(-1)

        return indices
