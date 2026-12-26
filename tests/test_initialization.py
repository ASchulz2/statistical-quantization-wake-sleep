import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from statistical_wake_sleep.initialization import (
    collect_posterior_statistics,
    load_recognition_warmup_checkpoint,
)
from statistical_wake_sleep.models import WakeSleepModel


@pytest.fixture
def model():
    torch.manual_seed(42)
    return WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=4,
        decoder_hidden_dims=(8, 8),
        recognition_hidden_dims=(8, 8),
    )


@pytest.fixture
def data_loader():
    torch.manual_seed(123)
    observations = torch.rand(11, 1, 2, 2)
    labels = torch.arange(11)

    return DataLoader(
        TensorDataset(observations, labels),
        batch_size=4,
        shuffle=False,
    )


@pytest.mark.parametrize("initial_training", [True, False])
def test_collect_posterior_statistics_shapes_and_model_mode(
    model,
    data_loader,
    initial_training,
):
    model.train(initial_training)

    statistics = collect_posterior_statistics(model, data_loader)

    assert statistics.num_samples == 11
    assert statistics.responsibilities.shape == (11, 3)
    assert statistics.means.shape == (11, 3, 2)
    assert statistics.variances.shape == (11, 3, 2)

    assert model.training is initial_training

    for tensor in (
        statistics.responsibilities,
        statistics.means,
        statistics.variances,
    ):
        assert tensor.device.type == "cpu"
        assert not tensor.requires_grad
        assert torch.isfinite(tensor).all()

    torch.testing.assert_close(
        statistics.responsibilities.sum(dim=-1),
        torch.ones(11),
    )

    assert torch.all(statistics.variances > 0.0)


def test_collect_posterior_statistics_is_deterministic(
    model,
    data_loader,
):
    first = collect_posterior_statistics(model, data_loader)
    second = collect_posterior_statistics(model, data_loader)

    torch.testing.assert_close(
        first.responsibilities,
        second.responsibilities,
    )
    torch.testing.assert_close(first.means, second.means)
    torch.testing.assert_close(first.variances, second.variances)


def test_collect_posterior_statistics_rejects_empty_loader(model):
    observations = torch.empty(0, 4)
    loader = DataLoader(
        TensorDataset(observations),
        batch_size=4,
    )

    with pytest.raises(ValueError, match="no samples"):
        collect_posterior_statistics(model, loader)


def test_collect_posterior_statistics_rejects_wrong_observation_shape(
    model,
):
    observations = torch.rand(5, 6)
    loader = DataLoader(
        TensorDataset(observations),
        batch_size=2,
    )

    with pytest.raises(ValueError, match="Expected observation dimension"):
        collect_posterior_statistics(model, loader)

def _warmup_checkpoint_payload(model, **config_overrides):
    config = {
        "dataset": "MNIST",
        "seed": 42,
        "num_components": model.num_components,
        "latent_dim": model.latent_dim,
        "observation_dim": model.observation_dim,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": "recognition-only",
    }
    config.update(config_overrides)

    return {
        "completed_epochs": 19,
        "model_state_dict": model.state_dict(),
        "extra_state": {
            "experiment_config": config,
            "best_mutual_information_epoch": 19,
            "best_validation_mutual_information": 2.486393,
        },
    }


def test_load_recognition_warmup_checkpoint_restores_model(
    model,
    tmp_path,
):
    torch.manual_seed(456)
    source_model = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=4,
        decoder_hidden_dims=(8, 8),
        recognition_hidden_dims=(8, 8),
    )

    path = tmp_path / "warmup.pt"
    torch.save(_warmup_checkpoint_payload(source_model), path)

    result = load_recognition_warmup_checkpoint(model, path)

    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(
            parameter,
            source_model.state_dict()[name],
        )

    assert result["completed_epochs"] == 19
    assert result["best_mutual_information_epoch"] == 19
    assert result["best_validation_mutual_information"] == pytest.approx(
        2.486393
    )


def test_load_recognition_warmup_checkpoint_rejects_incompatible_config(
    model,
    tmp_path,
):
    path = tmp_path / "warmup.pt"

    torch.save(
        _warmup_checkpoint_payload(
            model,
            categorical_prior="uniform",
        ),
        path,
    )

    with pytest.raises(ValueError, match="categorical_prior"):
        load_recognition_warmup_checkpoint(model, path)


def test_load_recognition_warmup_checkpoint_requires_best_mi_epoch(
    model,
    tmp_path,
):
    payload = _warmup_checkpoint_payload(model)
    payload["extra_state"]["best_mutual_information_epoch"] = 6

    path = tmp_path / "warmup.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="not the best-MI epoch"):
        load_recognition_warmup_checkpoint(model, path)


def test_load_recognition_warmup_checkpoint_rejects_missing_file(
    model,
    tmp_path,
):
    with pytest.raises(FileNotFoundError, match="Warm-up checkpoint"):
        load_recognition_warmup_checkpoint(
            model,
            tmp_path / "missing.pt",
        )

def _stage2_checkpoint_payload(model, **config_overrides):
    config = {
        "dataset": "MNIST",
        "seed": 42,
        "num_components": model.num_components,
        "latent_dim": model.latent_dim,
        "observation_dim": model.observation_dim,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": "posterior-codebook",
    }
    config.update(config_overrides)

    return {
        "completed_epochs": 19,
        "model_state_dict": model.state_dict(),
        "extra_state": {
            "experiment_config": config,
            "best_mutual_information_epoch": 19,
            "best_validation_mutual_information": 3.381625,
        },
    }


def test_load_stage2_checkpoint_restores_model_without_optimizer_state(
    model,
    tmp_path,
):
    from statistical_wake_sleep.initialization import load_stage2_checkpoint

    torch.manual_seed(456)
    source_model = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=4,
        decoder_hidden_dims=(8, 8),
        recognition_hidden_dims=(8, 8),
    )

    path = tmp_path / "stage2_best_mi.pt"
    torch.save(_stage2_checkpoint_payload(source_model), path)

    result = load_stage2_checkpoint(model, path)

    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(
            parameter,
            source_model.state_dict()[name],
        )

    assert result["completed_epochs"] == 19
    assert result["best_mutual_information_epoch"] == 19
    assert result["best_validation_mutual_information"] == pytest.approx(
        3.381625
    )


def test_load_stage2_checkpoint_rejects_incompatible_configuration(
    model,
    tmp_path,
):
    from statistical_wake_sleep.initialization import load_stage2_checkpoint

    path = tmp_path / "stage2.pt"
    torch.save(
        _stage2_checkpoint_payload(model, mutual_information_weight=0.0),
        path,
    )

    with pytest.raises(ValueError, match="mutual_information_weight"):
        load_stage2_checkpoint(model, path)


def test_load_stage2_checkpoint_requires_best_mi_checkpoint(
    model,
    tmp_path,
):
    from statistical_wake_sleep.initialization import load_stage2_checkpoint

    payload = _stage2_checkpoint_payload(model)
    payload["extra_state"]["best_mutual_information_epoch"] = 14

    path = tmp_path / "stage2.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="not the best-MI Stage 2 checkpoint"):
        load_stage2_checkpoint(model, path)


def test_load_recognition_warmup_checkpoint_rejects_architecture_mismatch(
    model,
    tmp_path,
):
    path = tmp_path / "warmup_conv.pt"
    torch.save(
        _warmup_checkpoint_payload(
            model,
            recognition_architecture="conv",
        ),
        path,
    )

    with pytest.raises(ValueError, match="recognition architecture"):
        load_recognition_warmup_checkpoint(model, path)


def test_load_recognition_warmup_checkpoint_rejects_decoder_architecture_mismatch(
    tmp_path,
):
    convolutional_model = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=784,
        decoder_architecture="conv",
        recognition_hidden_dims=(8, 8),
    )
    payload = _warmup_checkpoint_payload(
        convolutional_model,
        decoder_architecture="mlp",
    )
    path = tmp_path / "warmup_mlp.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="decoder_architecture"):
        load_recognition_warmup_checkpoint(convolutional_model, path)


def test_load_stage2_checkpoint_rejects_decoder_architecture_mismatch(
    tmp_path,
):
    from statistical_wake_sleep.initialization import load_stage2_checkpoint

    convolutional_model = WakeSleepModel(
        num_components=3,
        latent_dim=2,
        observation_dim=784,
        decoder_architecture="conv",
        recognition_hidden_dims=(8, 8),
    )
    payload = _stage2_checkpoint_payload(
        convolutional_model,
        decoder_architecture="mlp",
    )
    path = tmp_path / "stage2_mlp.pt"
    torch.save(payload, path)

    with pytest.raises(ValueError, match="decoder_architecture"):
        load_stage2_checkpoint(convolutional_model, path)


def _cifar10_warmstart_model():
    return WakeSleepModel(
        num_components=64,
        latent_dim=2,
        observation_dim=3072,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        image_shape=(3, 32, 32),
        observation_model="discretized_logistic",
        decoder_num_mixtures=5,
    )


@pytest.mark.parametrize(
    ("checkpoint_kind", "initialization"),
    [
        ("warmup", "recognition-only"),
        ("stage2", "posterior-codebook"),
    ],
)
def test_cifar10_checkpoint_initialization_accepts_matching_rgb_metadata(
    checkpoint_kind,
    initialization,
    tmp_path,
):
    from statistical_wake_sleep.initialization import load_stage2_checkpoint

    torch.manual_seed(123)
    source_model = _cifar10_warmstart_model()
    target_model = _cifar10_warmstart_model()

    config = {
        "dataset": "CIFAR10",
        "seed": 123,
        "num_components": 64,
        "codebook_structure": "spatial",
        "latent_dim": 2,
        "observation_dim": 3072,
        "recognition_architecture": "conv",
        "decoder_architecture": "conv",
        "observation_model": "discretized_logistic",
        "decoder_num_mixtures": 5,
        "categorical_prior": "learned",
        "mutual_information_weight": 0.5,
        "initialization": initialization,
    }
    checkpoint = {
        "completed_epochs": 19,
        "model_state_dict": source_model.state_dict(),
        "extra_state": {
            "experiment_config": config,
            "best_mutual_information_epoch": 19,
            "best_validation_mutual_information": 2.486393,
        },
    }
    checkpoint_path = tmp_path / f"{checkpoint_kind}_cifar10.pt"
    torch.save(checkpoint, checkpoint_path)

    if checkpoint_kind == "warmup":
        result = load_recognition_warmup_checkpoint(
            target_model,
            checkpoint_path,
            dataset="CIFAR10",
            seed=123,
        )
    else:
        result = load_stage2_checkpoint(
            target_model,
            checkpoint_path,
            dataset="CIFAR10",
            seed=123,
        )

    for name, parameter in target_model.state_dict().items():
        torch.testing.assert_close(
            parameter,
            source_model.state_dict()[name],
        )

    assert result["completed_epochs"] == 19
    assert target_model.generative.decoder.architecture == "conv"
    assert target_model.observation_model == "discretized_logistic"
