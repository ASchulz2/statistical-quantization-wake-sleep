
import pytest
import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.training import WakeSleepTrainer
from statistical_wake_sleep.training import trainer as trainer_module


@pytest.fixture
def model() -> WakeSleepModel:
    torch.manual_seed(123)

    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.fixture
def observations() -> torch.Tensor:
    torch.manual_seed(456)
    return torch.randint(0, 2, (5, 12)).float()


@pytest.fixture
def trainer(model) -> WakeSleepTrainer:
    config = TrainingConfig(
        epochs=2,
        learning_rate=1e-3,
        seed=42,
        device="cpu",
    )
    return WakeSleepTrainer(model, config)


def test_train_step_updates_both_parameter_groups(
    trainer,
    observations,
):
    generative_before = [
        parameter.detach().clone()
        for parameter in trainer.model.generative_parameters()
    ]
    recognition_before = [
        parameter.detach().clone()
        for parameter in trainer.model.recognition_parameters()
    ]

    metrics = trainer.train_step(observations)

    generative_after = list(trainer.model.generative_parameters())
    recognition_after = list(trainer.model.recognition_parameters())

    assert metrics.batch_size == 5
    assert torch.isfinite(torch.tensor(metrics.wake_loss))
    assert torch.isfinite(torch.tensor(metrics.sleep_loss))

    assert any(
        not torch.equal(before, after)
        for before, after in zip(generative_before, generative_after, strict=True)
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(recognition_before, recognition_after, strict=True)
    )

    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_train_step_accepts_image_batches_with_labels(trainer, observations):
    images = observations.reshape(5, 1, 3, 4)
    labels = torch.arange(5)

    metrics = trainer.train_step((images, labels))

    assert metrics.batch_size == 5


def test_fit_trains_for_configured_number_of_epochs(
    trainer,
    observations,
):
    labels = torch.arange(5)

    train_loader = [
        (observations[:3], labels[:3]),
        (observations[3:], labels[3:]),
    ]

    history = trainer.fit(train_loader)

    assert len(history) == 2
    assert len(trainer.history) == 2

    for epoch, metrics in enumerate(history, start=1):
        assert metrics.epoch == epoch
        assert metrics.num_samples == 5
        assert metrics.num_batches == 2
        assert torch.isfinite(torch.tensor(metrics.wake_loss))
        assert torch.isfinite(torch.tensor(metrics.sleep_loss))


def test_fit_accepts_epoch_override(trainer, observations):
    history = trainer.fit([observations], epochs=1)

    assert len(history) == 1
    assert history[0].epoch == 1


def test_fit_rejects_empty_data_loader(trainer):
    with pytest.raises(ValueError, match="produced no batches"):
        trainer.fit([])


def test_fit_rejects_one_shot_iterator_for_multiple_epochs(
    trainer,
    observations,
):
    train_iterator = iter([observations])

    with pytest.raises(TypeError, match="must be re-iterable"):
        trainer.fit(train_iterator, epochs=2)


def test_trainer_rejects_wrong_observation_dimension(model):
    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(device="cpu"),
    )
    invalid_observations = torch.zeros(5, 10)

    with pytest.raises(ValueError, match="Expected observation dimension 12"):
        trainer.train_step(invalid_observations)


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True])
def test_training_config_rejects_invalid_epochs(epochs):
    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        TrainingConfig(epochs=epochs)


@pytest.mark.parametrize("learning_rate", [0, -1.0, float("inf"), float("nan")])
def test_training_config_rejects_invalid_learning_rate(learning_rate):
    with pytest.raises(ValueError, match="learning_rate must be a positive finite"):
        TrainingConfig(learning_rate=learning_rate)


def test_training_config_rejects_invalid_seed():
    with pytest.raises(TypeError, match="seed must be an integer"):
        TrainingConfig(seed=1.5)

@pytest.mark.parametrize(
    "weight",
    [-0.1, float("inf"), float("nan"), True],
)
def test_training_config_rejects_invalid_mutual_information_weight(weight):
    with pytest.raises(ValueError, match="mutual_information_weight"):
        TrainingConfig(mutual_information_weight=weight)

def test_training_config_accepts_mutual_information_weight():
    config = TrainingConfig(mutual_information_weight=0.5)

    assert config.mutual_information_weight == 0.5


def test_training_config_accepts_codebook_update_mode():
    config = TrainingConfig(
        codebook_update="online-moments",
        online_moments_decay=0.95,
        online_moments_min_effective_mass=2.0,
    )

    assert config.codebook_update == "online-moments"
    assert config.online_moments_decay == 0.95


@pytest.mark.parametrize(
    "kwargs",
    [
        {"codebook_update": "invalid"},
        {"online_moments_decay": 1.0},
        {"online_moments_decay": -0.1},
        {"online_moments_min_effective_mass": 0.0},
        {"online_moments_variance_epsilon": 0.0},
        {"online_moments_reference_batch_size": 0},
    ],
)
def test_training_config_rejects_invalid_online_moment_settings(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)

@pytest.mark.parametrize(
    "estimator",
    ["sampled", "analytic", "disabled"],
)
def test_training_config_accepts_codebook_estimator(estimator):
    config = TrainingConfig(wake_codebook_estimator=estimator)

    assert config.wake_codebook_estimator == estimator


@pytest.mark.parametrize(
    "estimator",
    ["unknown", "", None],
)
def test_training_config_rejects_invalid_codebook_estimator(estimator):
    with pytest.raises(ValueError, match="wake_codebook_estimator"):
        TrainingConfig(wake_codebook_estimator=estimator)


@pytest.mark.parametrize("estimator", ["sampled", "analytic", "disabled"])
def test_train_step_with_online_moment_codebook_update(
    model,
    observations,
    estimator,
):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        wake_codebook_estimator=estimator,
        codebook_update="online-moments",
        online_moments_decay=0.0,
        online_moments_min_effective_mass=0.1,
        online_moments_reference_batch_size=observations.shape[0],
        seed=42,
        device="cpu",
    )
    trainer = WakeSleepTrainer(model, config)

    means_before = model.generative.codebook.means.detach().clone()
    decoder_before = model.generative.decoder.network[0].weight.detach().clone()

    metrics = trainer.train_step(observations)

    optimizer_parameters = {
        id(parameter)
        for group in trainer.generative_optimizer.param_groups
        for parameter in group["params"]
    }

    assert metrics.batch_size == observations.shape[0]
    assert trainer.codebook_moment_updater is not None
    assert trainer.codebook_moment_updater.num_updates == 1
    assert not model.generative.codebook.means.requires_grad
    assert not model.generative.codebook.raw_variances.requires_grad
    assert all(
        id(parameter) not in optimizer_parameters
        for parameter in (
            model.generative.codebook.means,
            model.generative.codebook.raw_variances,
        )
    )
    assert all(
        id(parameter) in optimizer_parameters
        for parameter in model.generative.decoder.parameters()
    )
    assert not torch.equal(means_before, model.generative.codebook.means)
    assert not torch.equal(
        decoder_before,
        model.generative.decoder.network[0].weight,
    )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_train_step_with_analytic_codebook_estimator(
    model,
    observations,
):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        mutual_information_weight=0.5,
        wake_codebook_estimator="analytic",
        seed=42,
        device="cpu",
    )

    trainer = WakeSleepTrainer(model, config)

    means_before = model.generative.codebook.means.detach().clone()
    variances_before = (
        model.generative.codebook.raw_variances.detach().clone()
    )

    metrics = trainer.train_step(observations)

    assert metrics.batch_size == observations.shape[0]
    assert torch.isfinite(torch.tensor(metrics.wake_loss))
    assert torch.isfinite(torch.tensor(metrics.sleep_loss))
    assert torch.isfinite(torch.tensor(metrics.mutual_information))

    assert not torch.equal(
        means_before,
        model.generative.codebook.means,
    )
    assert not torch.equal(
        variances_before,
        model.generative.codebook.raw_variances,
    )

    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("estimator", ["sampled", "analytic", "disabled"])
def test_online_moments_reuses_posterior_before_wake_and_sleep(
    model,
    observations,
    monkeypatch,
    estimator,
):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        wake_codebook_estimator=estimator,
        codebook_update="online-moments",
        online_moments_decay=0.0,
        online_moments_min_effective_mass=0.1,
        online_moments_reference_batch_size=observations.shape[0],
        seed=42,
        device="cpu",
    )
    trainer = WakeSleepTrainer(model, config)

    events = []
    posterior_parameters_seen = []
    recognition_calls = []

    original_forward = model.recognition.forward

    def tracked_forward(inputs):
        events.append("recognition")
        result = original_forward(inputs)
        recognition_calls.append(result)
        return result

    monkeypatch.setattr(
        model.recognition,
        "forward",
        tracked_forward,
    )

    original_update = trainer._update_codebook_from_posterior

    def tracked_update(posterior_parameters):
        events.append("codebook")
        posterior_parameters_seen.append(posterior_parameters)
        original_update(posterior_parameters)

    monkeypatch.setattr(
        trainer,
        "_update_codebook_from_posterior",
        tracked_update,
    )

    wake_name = {
        "sampled": "wake_objective",
        "analytic": "rao_blackwellized_wake_objective",
        "disabled": "wake_objective_without_codebook",
    }[estimator]

    original_wake = getattr(trainer_module, wake_name)

    def tracked_wake(*args, **kwargs):
        events.append("wake")
        posterior_parameters_seen.append(
            kwargs.get("posterior_parameters")
        )
        return original_wake(*args, **kwargs)

    monkeypatch.setattr(
        trainer_module,
        wake_name,
        tracked_wake,
    )

    original_sleep = trainer_module.sleep_objective

    def tracked_sleep(*args, **kwargs):
        events.append("sleep")
        return original_sleep(*args, **kwargs)

    monkeypatch.setattr(
        trainer_module,
        "sleep_objective",
        tracked_sleep,
    )

    trainer.train_step(observations)

    assert events == [
        "recognition",
        "codebook",
        "wake",
        "sleep",
        "recognition",
        "recognition",
    ]

    assert len(recognition_calls) == 3
    assert len(posterior_parameters_seen) == 2

    # The initial recognition output is reused by both operations.
    assert posterior_parameters_seen[0] is recognition_calls[0]
    assert posterior_parameters_seen[1] is posterior_parameters_seen[0]

def test_disabled_wake_estimator_preserves_online_codebook_updates(
    model,
    observations,
):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        wake_codebook_estimator="disabled",
        codebook_update="online-moments",
        online_moments_decay=0.0,
        online_moments_min_effective_mass=0.1,
        online_moments_reference_batch_size=observations.shape[0],
        seed=42,
        device="cpu",
    )

    trainer = WakeSleepTrainer(model, config)

    means_before = model.generative.codebook.means.detach().clone()
    decoder_before = model.generative.decoder.network[0].weight.detach().clone()

    metrics = trainer.train_step(observations)

    assert torch.isfinite(torch.tensor(metrics.wake_loss))
    assert torch.isfinite(torch.tensor(metrics.sleep_loss))

    assert trainer.codebook_moment_updater is not None
    assert trainer.codebook_moment_updater.num_updates == 1

    assert not torch.equal(
        means_before,
        model.generative.codebook.means,
    )

    assert not torch.equal(
        decoder_before,
        model.generative.decoder.network[0].weight,
    )

    assert all(parameter.grad is None for parameter in model.parameters())
