"""Recognition model for hybrid discrete-continuous latent variables."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .image_geometry import (
    ImageShape,
    resolve_image_shape,
    resolve_spatial_grid_shape,
    spatial_downsampling_stages,
    spatial_grid_shape,
)
from .multiscale import SpatialPyramidEncoder, default_multiscale_channels
from .networks import (
    ARCHITECTURE_NAMES,
    ActivationName,
    ArchitectureName,
    BiasInitName,
    WeightInitName,
    create_activation,
    initialize_conv2d_layer,
    initialize_linear_layer,
)
from .shared_latent import (
    SharedLatentContext,
    diagonal_normal_log_prob,
    sample_diagonal_normal,
)


class RecognitionModel(nn.Module):
    """Recognition distributions for discrete and continuous latent variables.

    Without a shared latent, the model factorizes as

        q_phi(k, z | x) = q_phi(k | x) q_phi(z | x, k).

    With a shared spatial latent, the joint factorization is

        q_phi(u, k, z | x)
            = q_phi(u | x) product_s q_phi(k_s | x, u)
              q_phi(z_s | x, u, k_s).

    The shared field is sampled explicitly. Conditional posterior methods
    require that sampled field; its posterior mean is not a substitute for
    marginalizing the shared latent.

    The global mode predicts one categorical variable and one conditional
    Gaussian per observation. The spatial mode retains the convolutional
    feature map and predicts one categorical variable and one conditional
    Gaussian per grid position. For a grid of H_g x W_g positions, the outputs
    are shaped (B, H_g * W_g, M) for categorical logits and
    (B, H_g * W_g, M, d) for Gaussian means and diagonal variances.

    All spatial positions share the same statistical codebook.

    Args:
        observation_dim: Dimension of the flattened observation.
        num_components: Number of categorical components M.
        latent_dim: Dimension d of the continuous latent variable.
        hidden_dims: Hidden dimensions of the MLP or dense feature head.
        conv_layers: Number of convolutional encoder layers when using conv.
        variance_floor: Strictly positive lower bound for variances.
        initial_variance: Initial value of every conditional variance.
    """

    def __init__(
        self,
        observation_dim: int = 784,
        num_components: int = 32,
        latent_dim: int = 2,
        hidden_dims: tuple[int, ...] = (512, 256),
        architecture: ArchitectureName = "mlp",
        variance_floor: float = 1e-4,
        initial_variance: float = 1.0,
        activation: ActivationName = "relu",
        weight_init: WeightInitName = "default",
        bias_init: BiasInitName = "default",
        bias_value: float = 0.0,
        head_weight_init: WeightInitName = "default",
        head_bias_init: BiasInitName = "default",
        head_bias_value: float = 0.0,
        negative_slope: float = 0.01,
        codebook_structure: str = "global",
        image_shape: ImageShape | None = None,
        conv_layers: int = 2,
        spatial_grid_size: int | None = None,
        conv_channels: tuple[int, ...] | None = None,
        convs_per_scale: int = 1,
        conv_kernel_size: int = 3,
        downsampling_mode: str = "strided_conv",
        shared_latent: bool = False,
        shared_conditioning_layers: int = 4,
    ) -> None:
        super().__init__()

        if architecture not in ARCHITECTURE_NAMES:
            raise ValueError(f"Unsupported recognition architecture: {architecture!r}.")
        if codebook_structure not in {"global", "spatial"}:
            raise ValueError("codebook_structure must be 'global' or 'spatial'.")
        if codebook_structure != "spatial" and spatial_grid_size is not None:
            raise ValueError(
                "spatial_grid_size can only be set for a spatial codebook."
            )
        if codebook_structure == "spatial" and architecture != "conv":
            raise ValueError("A spatial codebook requires the convolutional encoder.")
        if not isinstance(shared_latent, bool):
            raise TypeError("shared_latent must be a boolean.")
        if shared_latent and codebook_structure != "spatial":
            raise ValueError("A shared spatial latent requires a spatial codebook.")
        if (
            isinstance(shared_conditioning_layers, bool)
            or not isinstance(shared_conditioning_layers, int)
            or shared_conditioning_layers <= 0
        ):
            raise ValueError("shared_conditioning_layers must be a positive integer.")
        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")
        if num_components <= 0:
            raise ValueError("num_components must be positive.")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions.")
        if (
            isinstance(conv_layers, bool)
            or not isinstance(conv_layers, int)
            or conv_layers <= 0
        ):
            raise ValueError("conv_layers must be a positive integer.")
        if (
            isinstance(convs_per_scale, bool)
            or not isinstance(convs_per_scale, int)
            or convs_per_scale <= 0
        ):
            raise ValueError("convs_per_scale must be a positive integer.")
        if (
            isinstance(conv_kernel_size, bool)
            or not isinstance(conv_kernel_size, int)
            or conv_kernel_size <= 0
            or conv_kernel_size % 2 == 0
        ):
            raise ValueError("conv_kernel_size must be a positive odd integer.")
        if downsampling_mode not in {"strided_conv", "max_pool"}:
            raise ValueError(
                "downsampling_mode must be 'strided_conv' or 'max_pool'."
            )

        resolved_image_shape = (
            resolve_image_shape(image_shape, observation_dim)
            if architecture == "conv"
            else None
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

        if codebook_structure == "spatial":
            if architecture != "conv" or resolved_image_shape is None:
                raise ValueError(
                    "A spatial codebook requires the convolutional encoder."
                )
            downsampling_stages = spatial_downsampling_stages(
                resolved_image_shape,
                grid_shape,
            )
            expected_channels = downsampling_stages + 1
            default_channels = default_multiscale_channels(expected_channels)
        else:
            downsampling_stages = None
            if architecture == "conv" and conv_layers < 2:
                raise ValueError(
                    "A global convolutional recognition encoder requires "
                    "at least two convolutional layers."
                )
            expected_channels = conv_layers
            default_channels = (
                (32, 64) + (64,) * (conv_layers - 2)
                if conv_layers >= 2
                else (32,) * conv_layers
            )

        if conv_channels is None:
            resolved_conv_channels = default_channels
        else:
            if not isinstance(conv_channels, (tuple, list)):
                raise TypeError("conv_channels must be a sequence of positive integers.")
            resolved_conv_channels = tuple(conv_channels)
        if len(resolved_conv_channels) != expected_channels:
            raise ValueError(
                "conv_channels must contain one width per convolution for a "
                "global encoder, or one width per spatial scale for a spatial encoder."
            )
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width <= 0
            for width in resolved_conv_channels
        ):
            raise ValueError("conv_channels must contain only positive integers.")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")
        if initial_variance <= variance_floor:
            raise ValueError("initial_variance must exceed variance_floor.")

        self.observation_dim = observation_dim
        self.architecture = architecture
        self.codebook_structure = codebook_structure
        self.image_shape = resolved_image_shape
        self.spatial_shape = grid_shape if codebook_structure == "spatial" else None
        self.num_latent_positions = (
            grid_shape[0] * grid_shape[1]
            if codebook_structure == "spatial" and grid_shape is not None
            else 1
        )
        self.feature_dim = hidden_dims[-1]
        self.num_components = num_components
        self.latent_dim = latent_dim
        self.conv_layers = conv_layers
        self.conv_channels = resolved_conv_channels
        self.convs_per_scale = convs_per_scale
        self.conv_kernel_size = conv_kernel_size
        self.downsampling_mode = downsampling_mode
        self.num_spatial_downsampling_stages = downsampling_stages
        self.variance_floor = float(variance_floor)
        self.shared_latent_enabled = shared_latent
        self.shared_conditioning_layers = shared_conditioning_layers
        self.feature_channels = (
            resolved_conv_channels[-1] if codebook_structure == "spatial" else None
        )
        if shared_latent and resolved_conv_channels[-1] != latent_dim:
            raise ValueError(
                "A shared spatial latent requires latent_dim to equal the "
                "recognition bottleneck channel count."
            )

        # Shared observation encoder. The MLP path preserves the original
        # module layout and state-dictionary keys for existing checkpoints.
        if architecture == "mlp":
            dimensions = (observation_dim, *hidden_dims)
            layers: list[nn.Module] = []

            for in_features, out_features in zip(
                dimensions[:-1],
                dimensions[1:],
                strict=True,
            ):
                linear = nn.Linear(in_features, out_features)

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

            self.encoder = nn.Sequential(*layers)
        elif architecture == "conv":
            if codebook_structure == "spatial":
                self.encoder = SpatialPyramidEncoder(
                    resolved_image_shape,
                    grid_shape,
                    resolved_conv_channels,
                    convs_per_scale=convs_per_scale,
                    kernel_size=conv_kernel_size,
                    downsampling_mode=downsampling_mode,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )
            else:
                layers: list[nn.Module] = []
                for index, out_channels in enumerate(resolved_conv_channels):
                    in_channels = (
                        resolved_image_shape[0]
                        if index == 0
                        else resolved_conv_channels[index - 1]
                    )
                    if index < 2:
                        convolution = nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                        )
                    else:
                        convolution = nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=3,
                            stride=1,
                            padding=1,
                        )
                    initialize_conv2d_layer(
                        convolution,
                        activation=activation,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias_value=bias_value,
                        negative_slope=negative_slope,
                    )
                    layers.extend(
                        (
                            convolution,
                            create_activation(
                                activation,
                                negative_slope=negative_slope,
                            ),
                        )
                    )

                layers.append(nn.Flatten(start_dim=1))
                dimensions = (
                    resolved_conv_channels[-1] * grid_shape[0] * grid_shape[1],
                    *hidden_dims,
                )
                for in_features, out_features in zip(
                    dimensions[:-1], dimensions[1:], strict=True
                ):
                    linear = nn.Linear(in_features, out_features)
                    initialize_linear_layer(
                        linear,
                        activation=activation,
                        weight_init=weight_init,
                        bias_init=bias_init,
                        bias_value=bias_value,
                        negative_slope=negative_slope,
                    )
                    layers.extend(
                        (
                            linear,
                            create_activation(
                                activation,
                                negative_slope=negative_slope,
                            ),
                        )
                    )

                self.encoder = nn.Sequential(*layers)


        feature_dim = self.feature_dim

        # Global heads preserve the original state-dictionary layout. Spatial
        # heads emit one categorical/Gaussian parameter set at every grid site.
        if codebook_structure == "spatial":
            self.component_head = nn.Conv2d(
                resolved_conv_channels[-1], num_components, kernel_size=1
            )
            self.mean_head = nn.Conv2d(
                resolved_conv_channels[-1], num_components * latent_dim, kernel_size=1
            )
            self.raw_variance_head = nn.Conv2d(
                resolved_conv_channels[-1], num_components * latent_dim, kernel_size=1
            )
        else:
            self.component_head = nn.Linear(feature_dim, num_components)
            self.mean_head = nn.Linear(
                feature_dim,
                num_components * latent_dim,
            )
            self.raw_variance_head = nn.Linear(
                feature_dim,
                num_components * latent_dim,
            )

        # Categorical and Gaussian-mean heads have independent initialization.
        for head in (self.component_head, self.mean_head):
            initialize_linear_layer(
                head,
                activation="identity",
                weight_init=head_weight_init,
                bias_init=head_bias_init,
                bias_value=head_bias_value,
            )

        # Preserve the special variance-head initialization.
        target = initial_variance - variance_floor
        raw_initial = target + math.log(-math.expm1(-target))

        nn.init.zeros_(self.raw_variance_head.weight)
        nn.init.constant_(self.raw_variance_head.bias, raw_initial)

        if self.shared_latent_enabled:
            self.shared_mean_head = nn.Conv2d(
                self.feature_channels,
                latent_dim,
                kernel_size=1,
            )
            self.shared_raw_variance_head = nn.Conv2d(
                self.feature_channels,
                latent_dim,
                kernel_size=1,
            )
            initialize_conv2d_layer(
                self.shared_mean_head,
                activation="identity",
                weight_init=head_weight_init,
                bias_init=head_bias_init,
                bias_value=head_bias_value,
            )
            nn.init.zeros_(self.shared_raw_variance_head.weight)
            nn.init.constant_(self.shared_raw_variance_head.bias, raw_initial)

            conditional_layers: list[nn.Module] = []
            in_channels = self.feature_channels + latent_dim
            for _ in range(shared_conditioning_layers):
                convolution = nn.Conv2d(
                    in_channels,
                    self.feature_channels,
                    kernel_size=3,
                    padding=1,
                )
                initialize_conv2d_layer(
                    convolution,
                    activation=activation,
                    weight_init=weight_init,
                    bias_init=bias_init,
                    bias_value=bias_value,
                    negative_slope=negative_slope,
                )
                conditional_layers.extend(
                    (
                        convolution,
                        create_activation(
                            activation,
                            negative_slope=negative_slope,
                        ),
                    )
                )
                in_channels = self.feature_channels
            self.shared_conditioning_network = nn.Sequential(
                *conditional_layers
            )

    def encode_shared_context(
        self,
        x: torch.Tensor,
    ) -> SharedLatentContext:
        """Encode an observation batch and return q(u | x) parameters.

        The shared Gaussian parameters use channel-last layout (B, H, W, D).
        The retained deterministic features remain channels-first for the
        convolutional recognition heads.
        """
        if not self.shared_latent_enabled:
            raise RuntimeError(
                "encode_shared_context requires shared_latent=True."
            )
        if x.ndim != 2 or x.shape[1] != self.observation_dim:
            raise ValueError(
                "Shared spatial recognition expects observations with shape "
                f"(batch, {self.observation_dim})."
            )

        images = x.reshape(-1, *self.image_shape)
        features = self.encoder(images)
        if tuple(features.shape[-2:]) != self.spatial_shape:
            raise RuntimeError(
                "Recognition features must terminate exactly at the spatial "
                f"latent grid {self.spatial_shape}; received "
                f"{tuple(features.shape[-2:])}."
            )

        shared_mean = self.shared_mean_head(features).permute(0, 2, 3, 1)
        raw_variance = self.shared_raw_variance_head(features).permute(
            0, 2, 3, 1
        )
        shared_variance = self.variance_floor + F.softplus(raw_variance)

        return SharedLatentContext(
            features=features,
            mean=shared_mean.contiguous(),
            variance=shared_variance.contiguous(),
        )

    def conditional_parameters_from_context(
        self,
        context: SharedLatentContext,
        shared_latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return q(k | x,u) and q(z | x,u,k) parameters."""
        if not self.shared_latent_enabled:
            raise RuntimeError(
                "Conditional shared-latent parameters require shared_latent=True."
            )
        if not isinstance(context, SharedLatentContext):
            raise TypeError("context must be a SharedLatentContext instance.")
        if shared_latents.shape != context.mean.shape:
            raise ValueError(
                "shared_latents must have shape "
                f"{tuple(context.mean.shape)}; received "
                f"{tuple(shared_latents.shape)}."
            )
        if shared_latents.device != context.features.device:
            raise ValueError("shared_latents and recognition features must share a device.")
        if shared_latents.dtype != context.features.dtype:
            raise ValueError("shared_latents and recognition features must share a dtype.")

        shared_channels_first = shared_latents.permute(0, 3, 1, 2)
        conditional_input = torch.cat(
            (context.features, shared_channels_first),
            dim=1,
        )
        features = self.shared_conditioning_network(conditional_input)

        batch_size, _, height, width = features.shape
        logits = self.component_head(features).permute(0, 2, 3, 1)
        logits = logits.reshape(
            batch_size,
            height * width,
            self.num_components,
        )
        means_map = self.mean_head(features).reshape(
            batch_size,
            self.num_components,
            self.latent_dim,
            height,
            width,
        )
        means = means_map.permute(0, 3, 4, 1, 2).reshape(
            batch_size,
            height * width,
            self.num_components,
            self.latent_dim,
        )
        raw_variance_map = self.raw_variance_head(features).reshape(
            batch_size,
            self.num_components,
            self.latent_dim,
            height,
            width,
        )
        raw_variances = raw_variance_map.permute(0, 3, 4, 1, 2).reshape(
            batch_size,
            height * width,
            self.num_components,
            self.latent_dim,
        )
        variances = self.variance_floor + F.softplus(raw_variances)
        return logits, means, variances

    @staticmethod
    def sample_shared_from_context(
        context: SharedLatentContext,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Reparameterize q(u | x), returning (B, H, W, D)."""
        return sample_diagonal_normal(
            context.mean,
            context.variance,
            generator=generator,
        )

    @staticmethod
    def shared_log_prob_from_context(
        context: SharedLatentContext,
        shared_latents: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate log q(u | x), returning one scalar per observation."""
        return diagonal_normal_log_prob(
            shared_latents,
            context.mean,
            context.variance,
        ).sum(dim=(-3, -2, -1))

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return posterior logits, means, and variances.

        Args:
            x: Observations with shape (..., observation_dim).

        Returns:
            A tuple containing:
                logits: (..., M)
                means: (..., M, d)
                variances: (..., M, d)
        """
        if x.ndim < 1 or x.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected observations with final dimension "
                f"{self.observation_dim}; received shape {tuple(x.shape)}."
            )

        if self.shared_latent_enabled:
            if x.ndim != 2:
                raise ValueError(
                    "Shared spatial recognition expects observations with "
                    "shape (batch, observation_dim)."
                )
            if shared_latents is None:
                raise ValueError(
                    "shared_latents are required for q(k,z | x,u); "
                    "use encode_shared_context and sample_shared_from_context "
                    "to obtain the shared posterior sample."
                )
            context = self.encode_shared_context(x)
            return self.conditional_parameters_from_context(
                context,
                shared_latents,
            )
        if shared_latents is not None:
            raise ValueError(
                "shared_latents can only be supplied when shared_latent=True."
            )

        if self.architecture == "conv":
            leading_shape = x.shape[:-1]
            images = x.reshape(-1, *self.image_shape)
            features = self.encoder(images)
            if self.codebook_structure == "spatial":
                if tuple(features.shape[-2:]) != self.spatial_shape:
                    raise RuntimeError(
                        "Recognition features must terminate exactly at the "
                        f"spatial latent grid {self.spatial_shape}; received "
                        f"{tuple(features.shape[-2:])}."
                    )
                batch_size, _, height, width = features.shape
                logits = self.component_head(features).permute(0, 2, 3, 1)
                logits = logits.reshape(batch_size, height * width, self.num_components)
                means_map = self.mean_head(features).reshape(
                    batch_size, self.num_components, self.latent_dim, height, width
                )
                means = means_map.permute(0, 3, 4, 1, 2).reshape(
                    batch_size, height * width, self.num_components, self.latent_dim
                )
                raw_variance_map = self.raw_variance_head(features).reshape(
                    batch_size, self.num_components, self.latent_dim, height, width
                )
                raw_variances = raw_variance_map.permute(0, 3, 4, 1, 2).reshape(
                    batch_size, height * width, self.num_components, self.latent_dim
                )
            else:
                features = features.reshape(*leading_shape, self.feature_dim)
                logits = self.component_head(features)
                means = self.mean_head(features).reshape(
                    *leading_shape, self.num_components, self.latent_dim
                )
                raw_variances = self.raw_variance_head(features).reshape(
                    *leading_shape, self.num_components, self.latent_dim
                )
        else:
            features = self.encoder(x)
            logits = self.component_head(features)
            means = self.mean_head(features).reshape(
                *x.shape[:-1], self.num_components, self.latent_dim
            )
            raw_variances = self.raw_variance_head(features).reshape(
                *x.shape[:-1], self.num_components, self.latent_dim
            )

        variances = self.variance_floor + F.softplus(raw_variances)

        return logits, means, variances

    def component_probs(
        self,
        x: torch.Tensor,
        *,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return categorical probabilities, conditional on u when enabled.

        A shared-latent model cannot compute q(k | x) by merely evaluating at
        the mean of q(u | x); marginalization over u would be required.
        """
        logits, _, _ = self.forward(x, shared_latents=shared_latents)
        return F.softmax(logits, dim=-1)

    def log_prob_component(
        self,
        x: torch.Tensor,
        component_indices: torch.Tensor | int,
        *,
        posterior_parameters: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate log q_phi(k | x,u) for supplied shared-latent context."""
        logits, _, _ = (
            self.forward(x, shared_latents=shared_latents)
            if posterior_parameters is None
            else posterior_parameters
        )

        indices = torch.as_tensor(
            component_indices,
            dtype=torch.long,
            device=logits.device,
        )

        try:
            indices = torch.broadcast_to(indices, logits.shape[:-1])
        except RuntimeError as exc:
            raise ValueError(
                "Component indices must be broadcastable to the "
                "leading dimensions of the observations."
            ) from exc

        if torch.any((indices < 0) | (indices >= self.num_components)):
            raise ValueError("Component indices are out of range.")

        return torch.gather(
            F.log_softmax(logits, dim=-1),
            dim=-1,
            index=indices.unsqueeze(-1),
        ).squeeze(-1)

    @staticmethod
    def _select_components(
        values: torch.Tensor,
        component_indices: torch.Tensor,
        leading_shape: torch.Size,
    ) -> torch.Tensor:
        """Select one component along the component dimension."""
        indices = torch.as_tensor(
            component_indices,
            dtype=torch.long,
            device=values.device,
        )

        try:
            indices = torch.broadcast_to(indices, leading_shape)
        except RuntimeError as exc:
            raise ValueError(
                "Component indices must be broadcastable to the "
                "leading dimensions of the observations."
            ) from exc

        if torch.any((indices < 0) | (indices >= values.shape[-2])):
            raise ValueError("Component indices are out of range.")

        expanded_indices = indices.unsqueeze(-1).unsqueeze(-1).expand(
            *leading_shape,
            1,
            values.shape[-1],
        )

        return torch.gather(
            values,
            dim=-2,
            index=expanded_indices,
        ).squeeze(-2)

    def sample_components(
        self,
        x: torch.Tensor,
        *,
        shared_latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample component indices, conditional on u when enabled."""
        probabilities = self.component_probs(
            x,
            shared_latents=shared_latents,
        )
        leading_shape = probabilities.shape[:-1]

        flat_probabilities = probabilities.reshape(-1, self.num_components)

        indices = torch.multinomial(
            flat_probabilities,
            num_samples=1,
            replacement=True,
            generator=generator,
        )

        return indices.reshape(leading_shape)

    def sample_given_components(
        self,
        x: torch.Tensor,
        component_indices: torch.Tensor,
        *,
        shared_latents: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw z from q_phi(z | x,k), conditional on u when enabled."""
        _, means, variances = self.forward(
            x,
            shared_latents=shared_latents,
        )

        selected_means = self._select_components(
            means,
            component_indices,
            means.shape[:-2],
        )
        selected_variances = self._select_components(
            variances,
            component_indices,
            variances.shape[:-2],
        )

        noise = torch.randn(
            selected_means.shape,
            dtype=selected_means.dtype,
            device=selected_means.device,
            generator=generator,
        )

        return selected_means + torch.sqrt(selected_variances) * noise

    def sample_from_parameters(
        self,
        logits: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (k, z) using already computed recognition parameters."""
        if logits.ndim < 1 or logits.shape[-1] != self.num_components:
            raise ValueError("logits have an incompatible shape.")

        expected_shape = (
            *logits.shape[:-1],
            self.num_components,
            self.latent_dim,
        )

        if means.shape != expected_shape:
            raise ValueError(f"means must have shape {expected_shape}.")

        if variances.shape != expected_shape:
            raise ValueError(f"variances must have shape {expected_shape}.")

        probabilities = F.softmax(logits, dim=-1)
        leading_shape = probabilities.shape[:-1]

        flat_probabilities = probabilities.reshape(
            -1,
            self.num_components,
        )

        indices = torch.multinomial(
            flat_probabilities,
            num_samples=1,
            replacement=True,
            generator=generator,
        )

        component_indices = indices.reshape(leading_shape)

        selected_means = self._select_components(
            means,
            component_indices,
            leading_shape,
        )

        selected_variances = self._select_components(
            variances,
            component_indices,
            leading_shape,
        )

        noise = torch.randn(
            selected_means.shape,
            dtype=selected_means.dtype,
            device=selected_means.device,
            generator=generator,
        )

        latent_vectors = selected_means + (
            torch.sqrt(selected_variances) * noise
        )

        return component_indices, latent_vectors

    def sample_joint(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (u, k, z) from the joint spatial recognition posterior."""
        if not self.shared_latent_enabled:
            raise RuntimeError("sample_joint requires shared_latent=True.")
        context = self.encode_shared_context(x)
        shared_latents = self.sample_shared_from_context(
            context,
            generator=generator,
        )
        logits, means, variances = self.conditional_parameters_from_context(
            context,
            shared_latents,
        )
        component_indices, latent_vectors = self.sample_from_parameters(
            logits,
            means,
            variances,
            generator=generator,
        )
        return shared_latents, component_indices, latent_vectors

    def sample(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample (k, z) from q_phi(k, z | x).

        For shared-latent models the new sample_joint method should be used
        whenever the sampled shared field is also required by the decoder.
        """
        if self.shared_latent_enabled:
            raise RuntimeError(
                "sample() cannot discard the shared latent; use sample_joint()."
            )

        logits, means, variances = self.forward(x)
        return self.sample_from_parameters(
            logits,
            means,
            variances,
            generator=generator,
        )

    def component_log_probs(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        *,
        posterior_parameters: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate log q_phi(z | x, k) for all components.

        Args:
            x: Observations with shape (..., observation_dim).
            z: Latent vectors with shape (..., latent_dim).

        Returns:
            Log densities with shape (..., M).
        """
        if posterior_parameters is None:
            if self.shared_latent_enabled:
                if shared_latents is None:
                    raise ValueError(
                        "shared_latents are required to evaluate the "
                        "conditional Gaussian posterior."
                    )
                _, means, variances = self.forward(
                    x,
                    shared_latents=shared_latents,
                )
            else:
                _, means, variances = self.forward(x)
        else:
            _, means, variances = posterior_parameters

        expected_shape = (*means.shape[:-2], self.latent_dim)
        if z.shape != expected_shape:
            raise ValueError(
                f"Expected latent shape {expected_shape}; "
                f"received {tuple(z.shape)}."
            )

        difference = z.unsqueeze(-2) - means

        log_density = -0.5 * (
            math.log(2.0 * math.pi)
            + torch.log(variances)
            + difference.square() / variances
        )

        return log_density.sum(dim=-1)

    def log_prob_given_component(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        component_indices: torch.Tensor,
        *,
        posterior_parameters: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        shared_latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate log q_phi(z | x,u,k) for supplied shared-latent context."""
        all_log_probs = self.component_log_probs(
            x,
            z,
            posterior_parameters=posterior_parameters,
            shared_latents=shared_latents,
        )

        indices = torch.as_tensor(
            component_indices,
            dtype=torch.long,
            device=all_log_probs.device,
        )

        try:
            indices = torch.broadcast_to(indices, all_log_probs.shape[:-1])
        except RuntimeError as exc:
            raise ValueError(
                "Component indices must be broadcastable to the "
                "leading dimensions of the observations."
            ) from exc

        if torch.any((indices < 0) | (indices >= self.num_components)):
            raise ValueError("Component indices are out of range.")

        return torch.gather(
            all_log_probs,
            dim=-1,
            index=indices.unsqueeze(-1),
        ).squeeze(-1)
