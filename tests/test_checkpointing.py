
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from statistical_wake_sleep.checkpointing import (
    load_checkpoint,
    save_checkpoint,
)
from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training import WakeSleepTrainer


def make_training_setup(
    seed: int,
    data_seed: int | None = None,
    codebook_update: str = "gradient",
):
    if data_seed is None:
        data_seed = seed

    # Generate the dataset independently of model initialization.
    torch.manual_seed(data_seed)

    observations = torch.randint(0, 2, (12, 12)).float()
    labels = torch.arange(12)

    dataset = TensorDataset(observations, labels)

    loader_generator = torch.Generator().manual_seed(data_seed + 100)

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
    )

    # Model initialization and trainer sampling use the experiment seed.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            epochs=3,
            learning_rate=1e-3,
            seed=seed + 200,
            device="cpu",
            codebook_update=codebook_update,
            online_moments_reference_batch_size=4,
        ),
    )

    return trainer, loader


def test_checkpoint_saves_model_optimizer_and_history(tmp_path):
    trainer, loader = make_training_setup(123)

    trainer.fit(loader, epochs=1)

    path = tmp_path / "nested" / "checkpoint.pt"

    saved_path = save_checkpoint(
        path,
        trainer,
        train_loader=loader,
        extra_state={"experiment": "test", "best_epoch": 1},
    )

    assert saved_path.is_file()

    loaded = torch.load(
        saved_path,
        map_location="cpu",
        weights_only=True,
    )

    assert loaded["completed_epochs"] == 1
    assert len(loaded["trainer_history"]) == 1
    assert loaded["generative_optimizer_state_dict"]["state"]
    assert loaded["recognition_optimizer_state_dict"]["state"]
    assert loaded["train_loader_state"]["generator_state"] is not None
    assert loaded["extra_state"]["experiment"] == "test"

    assert not saved_path.with_name(saved_path.name + ".tmp").exists()


def test_checkpoint_restores_global_random_states(tmp_path):
    trainer, loader = make_training_setup(123)
    trainer.fit(loader, epochs=1)

    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        trainer,
        train_loader=loader,
    )

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(5)

    # Deliberately change all random states.
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    loader.generator.manual_seed(999)

    load_checkpoint(
        path,
        trainer,
        train_loader=loader,
    )

    actual_python = random.random()
    actual_numpy = np.random.random()
    actual_torch = torch.rand(5)

    assert actual_python == expected_python
    assert actual_numpy == expected_numpy
    torch.testing.assert_close(actual_torch, expected_torch)


def test_checkpoint_restores_dataloader_generator(tmp_path):
    trainer, loader = make_training_setup(123)
    trainer.fit(loader, epochs=1)

    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        trainer,
        train_loader=loader,
    )

    expected_state = loader.generator.get_state().clone()

    loader.generator.manual_seed(999)

    load_checkpoint(
        path,
        trainer,
        train_loader=loader,
    )

    assert torch.equal(loader.generator.get_state(), expected_state)


def test_checkpoint_resumes_training_exactly(tmp_path):
    # Reference run: train one epoch, save, then train another.
    trainer_reference, loader_reference = make_training_setup(123)

    trainer_reference.fit(loader_reference, epochs=1)

    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        trainer_reference,
        train_loader=loader_reference,
    )

    expected_metrics = trainer_reference.fit(
        loader_reference,
        epochs=1,
    )[0]

    expected_parameters = {
        name: parameter.detach().clone()
        for name, parameter in trainer_reference.model.named_parameters()
    }

    # Construct an independent trainer with different initial RNG states.
    trainer_resumed, loader_resumed = make_training_setup(
        999,
        data_seed=123,
    )

    checkpoint_info = load_checkpoint(
        path,
        trainer_resumed,
        train_loader=loader_resumed,
    )

    assert checkpoint_info["epoch"] == 1
    assert len(trainer_resumed.history) == 1

    actual_metrics = trainer_resumed.fit(
        loader_resumed,
        epochs=1,
    )[0]

    assert actual_metrics.epoch == expected_metrics.epoch
    assert actual_metrics.num_samples == expected_metrics.num_samples
    assert actual_metrics.num_batches == expected_metrics.num_batches
    assert actual_metrics.wake_loss == pytest.approx(
        expected_metrics.wake_loss,
        abs=1e-7,
    )
    assert actual_metrics.sleep_loss == pytest.approx(
        expected_metrics.sleep_loss,
        abs=1e-7,
    )

    for name, parameter in trainer_resumed.model.named_parameters():
        torch.testing.assert_close(
            parameter,
            expected_parameters[name],
            rtol=0,
            atol=0,
        )

    assert len(trainer_resumed.history) == 2


def test_checkpoint_restores_online_codebook_moment_state_exactly(tmp_path):
    trainer_reference, loader_reference = make_training_setup(
        123,
        codebook_update="online-moments",
    )
    trainer_reference.fit(loader_reference, epochs=1)

    path = tmp_path / "online_moments.pt"
    save_checkpoint(
        path,
        trainer_reference,
        train_loader=loader_reference,
    )

    expected_updater_state = trainer_reference.codebook_moment_updater_state_dict()
    expected_metrics = trainer_reference.fit(
        loader_reference,
        epochs=1,
    )[0]
    expected_parameters = {
        name: parameter.detach().clone()
        for name, parameter in trainer_reference.model.named_parameters()
    }

    trainer_resumed, loader_resumed = make_training_setup(
        999,
        data_seed=123,
        codebook_update="online-moments",
    )
    load_checkpoint(
        path,
        trainer_resumed,
        train_loader=loader_resumed,
    )

    actual_metrics = trainer_resumed.fit(
        loader_resumed,
        epochs=1,
    )[0]

    assert actual_metrics.wake_loss == pytest.approx(
        expected_metrics.wake_loss,
        abs=1e-7,
    )
    assert actual_metrics.sleep_loss == pytest.approx(
        expected_metrics.sleep_loss,
        abs=1e-7,
    )
    assert (
        trainer_resumed.codebook_moment_updater.num_updates
        == expected_updater_state["num_updates"] + len(loader_reference)
    )
    for name, parameter in trainer_resumed.model.named_parameters():
        torch.testing.assert_close(
            parameter,
            expected_parameters[name],
            rtol=0,
            atol=0,
        )


def test_checkpoint_rejects_missing_dataloader_when_state_was_saved(
    tmp_path,
):
    trainer, loader = make_training_setup(123)
    trainer.fit(loader, epochs=1)

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, trainer, train_loader=loader)

    with pytest.raises(ValueError, match="Pass the training DataLoader"):
        load_checkpoint(path, trainer)


def test_checkpoint_rejects_unsupported_version(tmp_path):
    trainer, loader = make_training_setup(123)
    trainer.fit(loader, epochs=1)

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, trainer, train_loader=loader)

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["format_version"] = 999
    torch.save(payload, path)

    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        load_checkpoint(path, trainer, train_loader=loader)


def test_checkpoint_rejects_nonzero_workers(tmp_path):
    trainer, _ = make_training_setup(123)

    dataset = TensorDataset(
        torch.zeros(4, 12),
        torch.zeros(4, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=2, num_workers=1)

    with pytest.raises(ValueError, match="num_workers=0"):
        save_checkpoint(
            tmp_path / "checkpoint.pt",
            trainer,
            train_loader=loader,
        )
