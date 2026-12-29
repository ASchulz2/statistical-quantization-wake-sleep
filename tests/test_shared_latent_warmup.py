from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training import ReconstructionWarmup


def _shared_warmup_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=5,
        latent_dim=16,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
        image_shape=(1, 28, 28),
        spatial_grid_size=7,
        recognition_conv_channels=(8, 8, 16),
        decoder_conv_channels=(16, 8, 8),
        shared_latent=True,
        shared_conditioning_layers=4,
    )


def test_reconstruction_warmup_trains_shared_posterior_with_standard_normal_kl() -> None:
    torch.manual_seed(821)
    model = _shared_warmup_model()
    observations = torch.randint(0, 2, (4, 784)).float()
    loader = DataLoader(
        TensorDataset(observations),
        batch_size=2,
        shuffle=False,
    )
    codebook_grad_flags = [
        parameter.requires_grad
        for parameter in model.generative.codebook.parameters()
    ]
    prior_grad_flags = [
        parameter.requires_grad
        for parameter in model.generative.spatial_prior.parameters()
    ]
    warmup = ReconstructionWarmup(
        model,
        learning_rate=1e-3,
        reconstruction_weight=1.0,
        conditional_codebook_kl_weight=0.05,
        commitment_mse_weight=0.05,
        mutual_information_weight=0.0,
        shared_latent_kl_weight=0.1,
        device=torch.device("cpu"),
    )

    metrics = warmup.train_epoch(loader)

    assert metrics.epoch == 1
    assert torch.isfinite(torch.tensor(metrics.total_objective))
    assert torch.isfinite(torch.tensor(metrics.shared_latent_kl))
    assert metrics.shared_latent_kl > 0.0
    assert [
        parameter.requires_grad
        for parameter in model.generative.codebook.parameters()
    ] == codebook_grad_flags
    assert [
        parameter.requires_grad
        for parameter in model.generative.spatial_prior.parameters()
    ] == prior_grad_flags
