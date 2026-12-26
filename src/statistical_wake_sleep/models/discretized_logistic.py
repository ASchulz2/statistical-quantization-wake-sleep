"""Discretized RGB mixture-of-logistics observation distribution.

The distribution follows the per-pixel channel factorization used by
PixelCNN++: red is modeled first, green is conditioned on observed red, and
blue is conditioned on observed red and green. Mixture assignments are
independent across pixel locations conditional on the decoder parameters.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


class DiscretizedLogisticMixture:
    """A discretized mixture of logistics for 8-bit RGB images.

    Parameters are represented in channel-first image layout:

    - mixture_logits: (B, K, H, W)
    - means: (B, K, 3, H, W)
    - log_scales: (B, K, 3, H, W)
    - coefficients: (B, K, 3, H, W)

    The three coefficients encode R -> G, R -> B, and G -> B dependencies.
    Inputs and samples use the 8-bit grid mapped linearly to [-1, 1].
    """

    channels = 3
    minimum_log_scale = -7.0
    bin_half_width = 1.0 / 255.0
    log_inverse_bin_width = math.log(127.5)

    def __init__(
        self,
        mixture_logits: Tensor,
        means: Tensor,
        log_scales: Tensor,
        coefficients: Tensor,
    ) -> None:
        if not all(
            isinstance(value, Tensor)
            for value in (mixture_logits, means, log_scales, coefficients)
        ):
            raise TypeError("All distribution parameters must be tensors.")

        if mixture_logits.ndim != 4:
            raise ValueError("mixture_logits must have shape (B, K, H, W).")

        batch_size, num_mixtures, height, width = mixture_logits.shape
        if min(batch_size, num_mixtures, height, width) <= 0:
            raise ValueError("Distribution dimensions must be positive.")

        expected_shape = (
            batch_size,
            num_mixtures,
            self.channels,
            height,
            width,
        )
        for name, value in (
            ("means", means),
            ("log_scales", log_scales),
            ("coefficients", coefficients),
        ):
            if value.shape != expected_shape:
                raise ValueError(
                    f"{name} must have shape {expected_shape}; "
                    f"received {tuple(value.shape)}."
                )

        parameters = (mixture_logits, means, log_scales, coefficients)
        if not all(torch.is_floating_point(value) for value in parameters):
            raise TypeError("Distribution parameters must be floating-point tensors.")

        reference_device = mixture_logits.device
        reference_dtype = mixture_logits.dtype
        if any(value.device != reference_device for value in parameters[1:]):
            raise ValueError("All distribution parameters must be on the same device.")
        if any(value.dtype != reference_dtype for value in parameters[1:]):
            raise ValueError("All distribution parameters must have the same dtype.")

        if not all(torch.isfinite(value).all() for value in parameters):
            raise ValueError("Distribution parameters must be finite.")

        if torch.any((coefficients < -1.0) | (coefficients > 1.0)):
            raise ValueError("coefficients must lie in [-1, 1].")

        self.mixture_logits = mixture_logits
        self.means = means
        self.log_scales = log_scales.clamp_min(self.minimum_log_scale)
        self.coefficients = coefficients

    @classmethod
    def from_parameter_tensor(
        cls,
        parameters: Tensor,
        num_mixtures: int,
    ) -> DiscretizedLogisticMixture:
        """Parse raw decoder output with 10*K channels into distribution params.

        The channel order is K mixture logits, 3*K means, 3*K log scales,
        followed by 3*K channel coefficients. RGB parameters are stored in
        channel-major order within each parameter group. Coefficients are
        constrained with tanh, as in the PixelCNN++ parameterization.
        """
        if (
            isinstance(num_mixtures, bool)
            or not isinstance(num_mixtures, int)
            or num_mixtures <= 0
        ):
            raise ValueError("num_mixtures must be a positive integer.")

        if not isinstance(parameters, Tensor) or parameters.ndim != 4:
            raise ValueError("parameters must have shape (B, 10*K, H, W).")

        expected_channels = 10 * num_mixtures
        if parameters.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} parameter channels for "
                f"{num_mixtures} mixtures; received {parameters.shape[1]}."
            )
        if not torch.is_floating_point(parameters):
            raise TypeError("parameters must be a floating-point tensor.")
        if not torch.isfinite(parameters).all():
            raise ValueError("parameters must be finite.")

        batch_size, _, height, width = parameters.shape
        mixture_logits, means_raw, scales_raw, coefficients_raw = torch.split(
            parameters,
            (num_mixtures, 3 * num_mixtures, 3 * num_mixtures, 3 * num_mixtures),
            dim=1,
        )

        def to_mixture_channel_layout(value: Tensor) -> Tensor:
            return value.reshape(
                batch_size,
                cls.channels,
                num_mixtures,
                height,
                width,
            ).permute(0, 2, 1, 3, 4).contiguous()

        return cls(
            mixture_logits=mixture_logits,
            means=to_mixture_channel_layout(means_raw),
            log_scales=to_mixture_channel_layout(scales_raw),
            coefficients=torch.tanh(
                to_mixture_channel_layout(coefficients_raw)
            ),
        )

    @property
    def num_mixtures(self) -> int:
        return self.mixture_logits.shape[1]

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return (
            self.channels,
            self.mixture_logits.shape[2],
            self.mixture_logits.shape[3],
        )

    def log_prob(self, value: Tensor) -> Tensor:
        """Return log probability mass per image, with shape (B,).

        The input must have shape (B, 3, H, W), with values in [-1, 1].
        Probability mass is computed by integrating each logistic density
        over the corresponding 8-bit quantization bin. Boundary bins use
        one-sided CDF probabilities.
        """
        if not isinstance(value, Tensor) or value.ndim != 4:
            raise ValueError("value must have shape (B, 3, H, W).")
        expected_shape = (
            self.mixture_logits.shape[0],
            *self.image_shape,
        )
        if value.shape != expected_shape:
            raise ValueError(
                f"Expected value shape {expected_shape}; "
                f"received {tuple(value.shape)}."
            )
        if not torch.is_floating_point(value):
            raise TypeError("value must be a floating-point tensor.")

        value = value.to(
            device=self.mixture_logits.device,
            dtype=self.mixture_logits.dtype,
        )
        if not torch.isfinite(value).all():
            raise ValueError("value must be finite.")
        if torch.any((value < -1.0) | (value > 1.0)):
            raise ValueError("value must lie in [-1, 1].")

        red, green, _ = value.unbind(dim=1)
        means_red = self.means[:, :, 0]
        means_green = (
            self.means[:, :, 1]
            + self.coefficients[:, :, 0] * red.unsqueeze(1)
        )
        means_blue = (
            self.means[:, :, 2]
            + self.coefficients[:, :, 1] * red.unsqueeze(1)
            + self.coefficients[:, :, 2] * green.unsqueeze(1)
        )
        conditional_means = torch.stack(
            (means_red, means_green, means_blue),
            dim=2,
        )

        centered_value = value.unsqueeze(1) - conditional_means
        inverse_scale = torch.exp(-self.log_scales)
        plus_input = inverse_scale * (
            centered_value + self.bin_half_width
        )
        minus_input = inverse_scale * (
            centered_value - self.bin_half_width
        )

        cdf_plus = torch.sigmoid(plus_input)
        cdf_minus = torch.sigmoid(minus_input)
        cdf_delta = cdf_plus - cdf_minus

        midpoint_input = inverse_scale * centered_value
        log_pdf_midpoint = (
            midpoint_input
            - self.log_scales
            - 2.0 * F.softplus(midpoint_input)
        )
        log_bin_mass = torch.where(
            cdf_delta > 1e-5,
            torch.log(cdf_delta.clamp_min(torch.finfo(cdf_delta.dtype).tiny)),
            log_pdf_midpoint - self.log_inverse_bin_width,
        )

        log_channel_mass = torch.where(
            value.unsqueeze(1) < -0.999,
            F.logsigmoid(plus_input),
            log_bin_mass,
        )
        log_channel_mass = torch.where(
            value.unsqueeze(1) > 0.999,
            F.logsigmoid(-minus_input),
            log_channel_mass,
        )

        # Marginalize the mixture independently at each pixel, then sum pixels.
        log_component_mass = log_channel_mass.sum(dim=2)
        log_mixture_weights = F.log_softmax(self.mixture_logits, dim=1)
        log_pixel_mass = torch.logsumexp(
            log_mixture_weights + log_component_mass,
            dim=1,
        )
        return log_pixel_mass.sum(dim=(-2, -1))

    @torch.no_grad()
    def sample(
        self,
        *,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw quantized RGB samples with shape (B, 3, H, W)."""
        batch_size, num_mixtures, height, width = self.mixture_logits.shape

        probabilities = torch.softmax(self.mixture_logits, dim=1)
        probabilities = probabilities.permute(0, 2, 3, 1).reshape(
            batch_size * height * width,
            num_mixtures,
        )
        selected_indices = torch.multinomial(
            probabilities,
            num_samples=1,
            generator=generator,
        ).reshape(batch_size, 1, height, width)

        gather_indices = selected_indices.unsqueeze(2).expand(
            batch_size,
            1,
            self.channels,
            height,
            width,
        )
        selected_means = self.means.gather(
            dim=1,
            index=gather_indices,
        ).squeeze(1)
        selected_log_scales = self.log_scales.gather(
            dim=1,
            index=gather_indices,
        ).squeeze(1)
        selected_coefficients = self.coefficients.gather(
            dim=1,
            index=gather_indices,
        ).squeeze(1)

        epsilon = torch.finfo(self.mixture_logits.dtype).eps
        uniform = torch.rand(
            selected_means.shape,
            dtype=selected_means.dtype,
            device=selected_means.device,
            generator=generator,
        ).clamp(min=epsilon, max=1.0 - epsilon)
        logistic_noise = torch.log(uniform) - torch.log1p(-uniform)

        red = (
            selected_means[:, 0]
            + torch.exp(selected_log_scales[:, 0]) * logistic_noise[:, 0]
        )
        green = (
            selected_means[:, 1]
            + selected_coefficients[:, 0] * red
            + torch.exp(selected_log_scales[:, 1]) * logistic_noise[:, 1]
        )
        blue = (
            selected_means[:, 2]
            + selected_coefficients[:, 1] * red
            + selected_coefficients[:, 2] * green
            + torch.exp(selected_log_scales[:, 2]) * logistic_noise[:, 2]
        )

        samples = torch.stack((red, green, blue), dim=1).clamp(-1.0, 1.0)
        # Map continuous logistic draws to the nearest 8-bit RGB level.
        return torch.round((samples + 1.0) * 127.5) / 127.5 - 1.0
