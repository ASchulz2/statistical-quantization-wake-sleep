from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training.warmup import ReconstructionWarmup


def make_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(16,),
        recognition_hidden_dims=(16,),
    )


def make_loader(seed: int = 17) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    observations = (
        torch.linspace(0.05, 0.95, 8 * 12).reshape(8, 12) >= 0.5
    ).float()
    return DataLoader(
        TensorDataset(observations),
        batch_size=4,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )


def make_warmup(model: WakeSleepModel) -> ReconstructionWarmup:
    return ReconstructionWarmup(
        model,
        learning_rate=1e-3,
        reconstruction_weight=1.0,
        conditional_codebook_kl_weight=0.05,
        commitment_mse_weight=0.05,
        mutual_information_weight=0.25,
        device=torch.device("cpu"),
    )


def test_reconstruction_warmup_updates_recognition_and_decoder_only() -> None:
    model = make_model()
    warmup = make_warmup(model)
    loader = make_loader()

    codebook_before = {
        name: value.detach().clone()
        for name, value in model.generative.codebook.state_dict().items()
    }
    recognition_before = next(model.recognition.parameters()).detach().clone()
    decoder_before = next(model.generative.decoder.parameters()).detach().clone()

    metrics = warmup.train_epoch(loader)

    assert metrics.epoch == 1
    assert metrics.num_samples == 8
    for value in (
        metrics.reconstruction_nll,
        metrics.conditional_codebook_kl,
        metrics.commitment_mse,
        metrics.mutual_information,
        metrics.total_objective,
    ):
        assert torch.isfinite(torch.tensor(value))

    assert not torch.equal(
        next(model.recognition.parameters()).detach(),
        recognition_before,
    )
    assert not torch.equal(
        next(model.generative.decoder.parameters()).detach(),
        decoder_before,
    )
    for name, value in model.generative.codebook.state_dict().items():
        torch.testing.assert_close(value, codebook_before[name])

    assert all(
        parameter.requires_grad
        for parameter in model.generative.codebook.parameters()
    )
    assert warmup.optimizer.state


def test_reconstruction_warmup_checkpoint_restores_model_optimizer_and_loader(
    tmp_path,
) -> None:
    torch.manual_seed(11)
    model = make_model()
    warmup = make_warmup(model)
    loader = make_loader(seed=23)
    config = {
        "dataset": "MNIST",
        "latent_dim": 2,
        "warmup": {
            "epochs": 3,
            "reconstruction_weight": 1.0,
            "conditional_codebook_kl_weight": 0.05,
            "commitment_mse_weight": 0.05,
            "mutual_information_weight": 0.25,
        },
    }

    warmup.train_epoch(loader)
    checkpoint_path = tmp_path / "warmup" / "latest.pt"
    history_path = tmp_path / "warmup" / "history.json"
    warmup.save_checkpoint(
        checkpoint_path,
        train_loader=loader,
        experiment_config=config,
    )
    warmup.save_history(history_path, experiment_config=config)

    checkpoint_loader = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint_loader["phase"] == "reconstruction_warmup"
    assert checkpoint_loader["completed_epochs"] == 1

    history_payload = json.loads(history_path.read_text(encoding="utf-8"))
    assert history_payload["completed_epochs"] == 1
    assert history_payload["epochs"][0]["epoch"] == 1

    restored_model = make_model()
    restored_warmup = make_warmup(restored_model)
    restored_loader = make_loader(seed=23)
    restored_warmup.load_checkpoint(
        checkpoint_path,
        train_loader=restored_loader,
        experiment_config=config,
    )

    assert restored_warmup.completed_epochs == 1
    assert restored_warmup.history == warmup.history
    assert len(restored_warmup.optimizer.state) == len(warmup.optimizer.state)
    for name, value in restored_model.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[name])
    torch.testing.assert_close(
        restored_loader.generator.get_state(),
        loader.generator.get_state(),
    )


def test_reconstruction_warmup_checkpoint_rejects_configuration_changes(
    tmp_path,
) -> None:
    model = make_model()
    warmup = make_warmup(model)
    loader = make_loader()
    checkpoint_path = tmp_path / "latest.pt"
    original_config = {"dataset": "MNIST", "latent_dim": 2, "warmup_epochs": 5}

    warmup.save_checkpoint(
        checkpoint_path,
        train_loader=loader,
        experiment_config=original_config,
    )

    restored = ReconstructionWarmup(
        make_model(),
        learning_rate=1e-3,
        reconstruction_weight=1.0,
        conditional_codebook_kl_weight=0.05,
        commitment_mse_weight=0.05,
        mutual_information_weight=0.25,
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="configuration differs"):
        restored.load_checkpoint(
            checkpoint_path,
            train_loader=make_loader(),
            experiment_config={
                "dataset": "CIFAR10",
                "latent_dim": 2,
                "warmup_epochs": 5,
            },
        )
