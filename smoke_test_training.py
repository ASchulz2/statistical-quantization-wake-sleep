
import math

import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.data import (
    MNISTConfig,
    create_mnist_dataloaders,
)
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.reproducibility import seed_everything
from statistical_wake_sleep.training import WakeSleepTrainer


def main() -> None:
    seed_everything(42)

    data = create_mnist_dataloaders(
        MNISTConfig(
            data_dir="data",
            batch_size=128,
            validation_fraction=0.2,
            seed=42,
            num_workers=0,
            download=True,
        )
    )

    model = WakeSleepModel(
        num_components=32,
        latent_dim=2,
        observation_dim=784,
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            learning_rate=1e-3,
            seed=42,
            device="auto",
        ),
    )

    print("Device:", trainer.device)

    if trainer.device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(trainer.device))

    batch = next(iter(data.train))
    metrics = trainer.train_step(batch)

    print("\nTraining step completed")
    print("Wake loss:", metrics.wake_loss)
    print("Sleep loss:", metrics.sleep_loss)
    print("Batch size:", metrics.batch_size)

    assert math.isfinite(metrics.wake_loss)
    assert math.isfinite(metrics.sleep_loss)

    assert all(
        torch.isfinite(parameter).all()
        for parameter in model.parameters()
    )

    codebook = model.generative.codebook

    print("\nCodebook diagnostics")
    print("Minimum variance:", codebook.variances.min().item())
    print("Maximum variance:", codebook.variances.max().item())
    print("Prior probability sum:", codebook.prior_probs.sum().item())

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
