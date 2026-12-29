
import pytest
import torch

from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    RecognitionObjectiveWeights,
    SleepLossWeights,
    WakeLossWeights,
)
from statistical_wake_sleep.training import WakeSleepTrainer
from statistical_wake_sleep.training import step_executor as step_executor_module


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
    ["sampled", "posterior", "analytic", "disabled"],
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


@pytest.mark.parametrize(
    "estimator", ["sampled", "posterior", "analytic", "disabled"]
)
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


def test_online_moments_accumulate_soft_posterior_responsibilities(
    model,
    observations,
):
    with torch.no_grad():
        logits, _, _ = model.recognition(observations)
        responsibilities = torch.softmax(logits, dim=-1)
        expected_mass = responsibilities.to(torch.float64).sum(dim=0)
        hard_counts = torch.bincount(
            responsibilities.argmax(dim=-1),
            minlength=model.num_components,
        ).to(torch.float64)

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            codebook_update="online-moments",
            online_moments_decay=0.0,
            online_moments_min_effective_mass=0.1,
            online_moments_reference_batch_size=observations.shape[0],
            wake_codebook_estimator="posterior",
            device="cpu",
        ),
    )

    trainer.train_step(observations)

    updater = trainer.codebook_moment_updater
    assert updater is not None
    torch.testing.assert_close(updater._mass_ema, expected_mass)
    assert not torch.allclose(updater._mass_ema, hard_counts)


@pytest.mark.parametrize("estimator", ["posterior", "analytic"])
def test_train_step_with_posterior_codebook_estimator(
    model,
    observations,
    estimator,
):
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        mutual_information_weight=0.5,
        wake_codebook_estimator=estimator,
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



@pytest.mark.parametrize(
    "estimator", ["sampled", "posterior", "analytic", "disabled"]
)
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

    original_update = trainer.step_executor._update_codebook_from_posterior

    def tracked_update(posterior_parameters):
        events.append("codebook")
        posterior_parameters_seen.append(posterior_parameters)
        original_update(posterior_parameters)

    monkeypatch.setattr(
        trainer.step_executor,
        "_update_codebook_from_posterior",
        tracked_update,
    )

    original_wake = step_executor_module.wake_objective_terms

    def tracked_wake(*args, **kwargs):
        events.append("wake")
        posterior_parameters_seen.append(
            kwargs.get("posterior_parameters")
        )
        return original_wake(*args, **kwargs)

    monkeypatch.setattr(
        step_executor_module,
        "wake_objective_terms",
        tracked_wake,
    )

    original_sleep = step_executor_module.sleep_objective_terms

    def tracked_sleep(*args, **kwargs):
        events.append("sleep")
        return original_sleep(*args, **kwargs)

    monkeypatch.setattr(
        step_executor_module,
        "sleep_objective_terms",
        tracked_sleep,
    )

    trainer.train_step(observations)

    assert events == [
        "recognition",
        "codebook",
        "wake",
        "sleep",
        "recognition",
    ]

    assert len(recognition_calls) == 2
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


def test_trainer_applies_wake_and_sleep_weights_independently(
    model,
    observations,
):
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=2.0,
            categorical_prior_nll=0.0,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.0,
            conditional_gaussian_posterior_nll=3.0,
        ),
        recognition=RecognitionObjectiveWeights(),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
        ),
    )

    prior_before = model.generative.codebook.logits.detach().clone()
    codebook_means_before = (
        model.generative.codebook.means.detach().clone()
    )
    decoder_before = (
        model.generative.decoder.network[0].weight.detach().clone()
    )
    categorical_head_before = (
        model.recognition.component_head.weight.detach().clone()
    )

    metrics = trainer.train_step(observations)

    assert metrics.wake_loss == pytest.approx(
        2.0 * metrics.wake_decoder_nll
    )
    assert metrics.sleep_loss == pytest.approx(
        3.0 * metrics.sleep_conditional_gaussian_posterior_nll
    )

    # Disabled Wake terms do not update their parameter groups.
    torch.testing.assert_close(
        model.generative.codebook.logits,
        prior_before,
    )
    torch.testing.assert_close(
        model.generative.codebook.means,
        codebook_means_before,
    )

    # The enabled Wake decoder term updates the decoder.
    assert not torch.equal(
        decoder_before,
        model.generative.decoder.network[0].weight,
    )

    # The categorical Sleep term is disabled.
    torch.testing.assert_close(
        model.recognition.component_head.weight,
        categorical_head_before,
    )

    # The Gaussian Sleep term remains active.
    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_training_config_uses_nested_mutual_information_weight():
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.5,
        ),
    )

    config = TrainingConfig(objective_config=objective_config)

    assert config.mutual_information_weight == 0.5
    assert (
        config.objective_config.recognition.mutual_information_reward
        == 0.5
    )


def test_training_config_rejects_conflicting_legacy_mi_weight():
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.5,
        ),
    )

    with pytest.raises(ValueError, match="conflicts"):
        TrainingConfig(
            mutual_information_weight=0.2,
            objective_config=objective_config,
        )

def test_mutual_information_is_measured_when_reward_is_disabled(
    model,
    observations,
    monkeypatch,
):
    expected_mutual_information = 0.375
    calls = []

    def fake_categorical_mutual_information(
        received_model,
        received_observations,
        *,
        posterior_parameters=None
    ):
        calls.append(
            {
                "model": received_model,
                "observations": received_observations.detach().clone(),
                "grad_enabled": torch.is_grad_enabled(),
            }
        )
        return received_observations.new_tensor(
            expected_mutual_information
        )

    monkeypatch.setattr(
        step_executor_module,
        "categorical_mutual_information",
        fake_categorical_mutual_information,
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            mutual_information_weight=0.0,
            seed=42,
            device="cpu",
        ),
    )

    metrics = trainer.train_step(observations)

    # MI must be evaluated even when its reward weight is zero.
    assert len(calls) == 1
    assert calls[0]["model"] is model
    torch.testing.assert_close(
        calls[0]["observations"],
        observations,
    )

    # The diagnostic must not create gradients when its reward is disabled.
    assert calls[0]["grad_enabled"] is False

    # The measured value must remain available in the training metrics.
    assert metrics.mutual_information == pytest.approx(
        expected_mutual_information
    )

def test_conditional_codebook_kl_is_measured_when_weight_is_zero(
    model,
    observations,
    monkeypatch,
):
    expected_kl = 0.625
    calls = []

    def fake_conditional_codebook_kl(
        received_model,
        received_observations,
        *,
        posterior_parameters=None,
    ):
        calls.append(torch.is_grad_enabled())
        assert received_model is model
        torch.testing.assert_close(received_observations, observations)
        return received_observations.new_tensor(expected_kl)

    monkeypatch.setattr(
        step_executor_module,
        "conditional_codebook_kl",
        fake_conditional_codebook_kl,
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(device="cpu"),
    )

    metrics = trainer.train_step(observations)

    assert calls == [False]
    assert metrics.recognition_conditional_codebook_kl == pytest.approx(
        expected_kl
    )


def test_conditional_codebook_kl_updates_only_recognition(
    model,
    observations,
):
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=0.0,
            categorical_prior_nll=0.0,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.0,
            conditional_gaussian_posterior_nll=0.0,
        ),
        recognition=RecognitionObjectiveWeights(
            conditional_codebook_kl=0.5,
        ),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
            seed=42,
        ),
    )

    generative_before = [
        parameter.detach().clone()
        for parameter in model.generative.parameters()
    ]
    recognition_before = [
        parameter.detach().clone()
        for parameter in model.recognition.parameters()
    ]

    metrics = trainer.train_step(observations)

    generative_after = list(model.generative.parameters())
    recognition_after = list(model.recognition.parameters())

    assert metrics.wake_loss == pytest.approx(0.0)
    assert metrics.sleep_loss == pytest.approx(0.0)
    assert metrics.recognition_conditional_codebook_kl > 0.0

    assert all(
        torch.equal(before, after)
        for before, after in zip(
            generative_before,
            generative_after,
            strict=True,
        )
    )

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            recognition_before,
            recognition_after,
            strict=True,
        )
    )

    assert all(parameter.grad is None for parameter in model.parameters())

def test_commitment_mse_is_measured_when_weight_is_zero(
    model,
    observations,
    monkeypatch,
):
    expected_mse = 0.625
    calls = []

    def fake_soft_commitment_mse(
        received_model,
        received_observations,
        *,
        posterior_parameters=None,
    ):
        calls.append(torch.is_grad_enabled())
        assert received_model is model
        torch.testing.assert_close(received_observations, observations)
        return received_observations.new_tensor(expected_mse)

    monkeypatch.setattr(
        step_executor_module,
        "soft_commitment_mse",
        fake_soft_commitment_mse,
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(device="cpu"),
    )

    metrics = trainer.train_step(observations)

    assert calls == [False]
    assert (
        metrics.recognition_soft_commitment_mse_per_dimension
        == pytest.approx(expected_mse)
    )

def test_commitment_mse_updates_only_recognition(
    model,
    observations,
):
    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=0.0,
            categorical_prior_nll=0.0,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.0,
            conditional_gaussian_posterior_nll=0.0,
        ),
        recognition=RecognitionObjectiveWeights(
            commitment_mse=0.5,
        ),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
            seed=42,
        ),
    )

    generative_before = [
        parameter.detach().clone()
        for parameter in model.generative.parameters()
    ]
    recognition_before = [
        parameter.detach().clone()
        for parameter in model.recognition.parameters()
    ]

    metrics = trainer.train_step(observations)

    generative_after = list(model.generative.parameters())
    recognition_after = list(model.recognition.parameters())

    assert metrics.wake_loss == pytest.approx(0.0)
    assert metrics.sleep_loss == pytest.approx(0.0)
    assert metrics.recognition_soft_commitment_mse_per_dimension > 0.0

    assert all(
        torch.equal(before, after)
        for before, after in zip(
            generative_before,
            generative_after,
            strict=True,
        )
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            recognition_before,
            recognition_after,
            strict=True,
        )
    )

def test_generative_regularizers_are_measured_when_weights_are_zero(
    model,
    observations,
    monkeypatch,
):
    calls = []

    def fake_prior_kl(received_model):
        calls.append(("prior", torch.is_grad_enabled()))
        assert received_model is model
        return observations.new_tensor(0.25)

    def fake_codebook_kl(received_model):
        calls.append(("codebook", torch.is_grad_enabled()))
        assert received_model is model
        return observations.new_tensor(0.75)

    monkeypatch.setattr(
        step_executor_module,
        "categorical_prior_uniform_kl",
        fake_prior_kl,
    )
    monkeypatch.setattr(
        step_executor_module,
        "codebook_standard_normal_kl",
        fake_codebook_kl,
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(device="cpu"),
    )
    metrics = trainer.train_step(observations)

    assert calls == [
        ("prior", False),
        ("codebook", False),
    ]
    assert metrics.generative_categorical_prior_uniform_kl == pytest.approx(0.25)
    assert metrics.generative_codebook_standard_normal_kl == pytest.approx(0.75)

def test_categorical_prior_uniform_kl_updates_only_prior_logits(
    model,
    observations,
):
    from statistical_wake_sleep.objectives import GenerativeRegularizerWeights

    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.logits.copy_(
            torch.tensor([-2.0, -0.5, 0.7, 1.3])
        )

    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=0.0,
            categorical_prior_nll=0.0,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.0,
            conditional_gaussian_posterior_nll=0.0,
        ),
        generative_regularizers=GenerativeRegularizerWeights(
            categorical_prior_uniform_kl=0.5,
        ),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
        ),
    )

    logits_before = codebook.logits.detach().clone()
    means_before = codebook.means.detach().clone()
    variances_before = codebook.raw_variances.detach().clone()
    decoder_before = [
        parameter.detach().clone()
        for parameter in model.generative.decoder.parameters()
    ]
    recognition_before = [
        parameter.detach().clone()
        for parameter in model.recognition.parameters()
    ]

    metrics = trainer.train_step(observations)

    assert metrics.generative_categorical_prior_uniform_kl > 0.0
    assert not torch.equal(logits_before, codebook.logits)

    assert torch.equal(means_before, codebook.means)
    assert torch.equal(variances_before, codebook.raw_variances)

    assert all(
        torch.equal(before, after)
        for before, after in zip(
            decoder_before,
            model.generative.decoder.parameters(),
            strict=True,
        )
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            recognition_before,
            model.recognition.parameters(),
            strict=True,
        )
    )

def test_codebook_standard_normal_kl_updates_only_codebook_moments(
    model,
    observations,
):
    from statistical_wake_sleep.objectives import GenerativeRegularizerWeights

    codebook = model.generative.codebook

    with torch.no_grad():
        codebook.means.copy_(
            torch.tensor(
                [
                    [0.2, -0.4],
                    [0.5, 0.1],
                    [-0.3, 0.7],
                    [0.0, -0.2],
                ]
            )
        )
        codebook.raw_variances.add_(0.25)

    objective_config = ObjectiveConfig(
        wake=WakeLossWeights(
            decoder_nll=0.0,
            categorical_prior_nll=0.0,
            codebook_nll=0.0,
        ),
        sleep=SleepLossWeights(
            categorical_posterior_nll=0.0,
            conditional_gaussian_posterior_nll=0.0,
        ),
        generative_regularizers=GenerativeRegularizerWeights(
            codebook_standard_normal_kl=0.5,
        ),
    )

    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
        ),
    )

    means_before = codebook.means.detach().clone()
    variances_before = codebook.raw_variances.detach().clone()
    logits_before = codebook.logits.detach().clone()

    decoder_before = [
        parameter.detach().clone()
        for parameter in model.generative.decoder.parameters()
    ]
    recognition_before = [
        parameter.detach().clone()
        for parameter in model.recognition.parameters()
    ]

    metrics = trainer.train_step(observations)

    assert metrics.generative_codebook_standard_normal_kl > 0.0

    assert not torch.equal(means_before, codebook.means)
    assert not torch.equal(variances_before, codebook.raw_variances)
    assert torch.equal(logits_before, codebook.logits)

    assert all(
        torch.equal(before, after)
        for before, after in zip(
            decoder_before,
            model.generative.decoder.parameters(),
            strict=True,
        )
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            recognition_before,
            model.recognition.parameters(),
            strict=True,
        )
    )

def test_codebook_kl_rejects_online_moments_mode(model):
    from statistical_wake_sleep.objectives import GenerativeRegularizerWeights

    objective_config = ObjectiveConfig(
        generative_regularizers=GenerativeRegularizerWeights(
            codebook_standard_normal_kl=0.1,
        ),
    )

    with pytest.raises(ValueError, match="codebook_update='gradient'"):
        WakeSleepTrainer(
            model,
            TrainingConfig(
                objective_config=objective_config,
                codebook_update="online-moments",
                device="cpu",
            ),
        )


def test_prior_uniform_kl_rejects_fixed_prior():
    from statistical_wake_sleep.objectives import GenerativeRegularizerWeights

    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
        learnable_prior=False,
    )

    objective_config = ObjectiveConfig(
        generative_regularizers=GenerativeRegularizerWeights(
            categorical_prior_uniform_kl=0.1,
        ),
    )

    with pytest.raises(ValueError, match="learnable categorical prior"):
        WakeSleepTrainer(
            model,
            TrainingConfig(
                objective_config=objective_config,
                device="cpu",
            ),
        )


@pytest.mark.parametrize("codebook_update", ["gradient", "online-moments"])
def test_spatial_model_completes_posterior_driven_codebook_update_step(
    codebook_update,
):
    torch.manual_seed(51)
    model = WakeSleepModel(
        num_components=49,
        latent_dim=128,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    batch_size = 2
    config = TrainingConfig(
        epochs=1,
        learning_rate=1e-3,
        mutual_information_weight=0.5,
        wake_codebook_estimator="posterior",
        codebook_update=codebook_update,
        online_moments_decay=0.0,
        online_moments_min_effective_mass=0.1,
        online_moments_reference_batch_size=batch_size * 49,
        sleep_diagnostics_reference_batch_size=batch_size * 49,
        seed=52,
        device="cpu",
    )
    trainer = WakeSleepTrainer(model, config)
    observations = torch.randint(0, 2, (batch_size, 784)).float()
    means_before = model.generative.codebook.means.detach().clone()
    variances_before = (
        model.generative.codebook.raw_variances.detach().clone()
    )

    metrics = trainer.train_step(observations)

    assert metrics.batch_size == batch_size
    assert torch.isfinite(torch.tensor(metrics.wake_loss))
    assert torch.isfinite(torch.tensor(metrics.sleep_loss))
    assert torch.isfinite(torch.tensor(metrics.mutual_information))
    if codebook_update == "online-moments":
        updater = trainer.codebook_moment_updater
        assert updater is not None
        assert updater.num_updates == 1
        assert not model.generative.codebook.means.requires_grad
        assert not model.generative.codebook.raw_variances.requires_grad
    else:
        assert trainer.codebook_moment_updater is None
        assert model.generative.codebook.means.requires_grad
        assert model.generative.codebook.raw_variances.requires_grad
        assert not torch.equal(
            means_before, model.generative.codebook.means
        )
        assert not torch.equal(
            variances_before, model.generative.codebook.raw_variances
        )
    assert all(parameter.grad is None for parameter in model.parameters())


def test_sleep_moment_matching_contributes_to_recognition_objective(
    model,
    observations,
):
    sleep_weights = SleepLossWeights(
        categorical_posterior_nll=0.5,
        conditional_gaussian_posterior_nll=2.0,
        moment_matching=0.25,
        moment_matching_variance_weight=1.5,
    )
    objective_config = ObjectiveConfig(
        sleep=sleep_weights,
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.1,
            categorical_prior_kl=0.05,
            conditional_codebook_kl=0.04,
            commitment_mse=0.03,
            standard_normal_kl=0.02,
        ),
        generative_regularizers=GenerativeRegularizerWeights(
            categorical_prior_uniform_kl=0.08,
            codebook_standard_normal_kl=0.07,
        ),
    )
    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            objective_config=objective_config,
            device="cpu",
        ),
    )

    metrics = trainer.train_step(observations)

    expected_sleep_loss = (
        0.5 * metrics.sleep_categorical_posterior_nll
        + 2.0 * metrics.sleep_conditional_gaussian_posterior_nll
        + 0.25 * metrics.sleep_moment_matching_loss
    )
    assert metrics.sleep_loss == pytest.approx(expected_sleep_loss)

    expected_recognition_objective = (
        metrics.sleep_loss
        - 0.1 * metrics.mutual_information
        + 0.05 * metrics.recognition_categorical_prior_kl
        + 0.04 * metrics.recognition_conditional_codebook_kl
        + 0.03 * metrics.recognition_soft_commitment_mse_per_dimension
        + 0.02 * metrics.recognition_standard_normal_kl
    )
    expected_generative_objective = (
        metrics.wake_loss
        + 0.08 * metrics.generative_categorical_prior_uniform_kl
        + 0.07 * metrics.generative_codebook_standard_normal_kl
    )
    assert metrics.recognition_objective == pytest.approx(
        expected_recognition_objective
    )
    assert metrics.generative_objective == pytest.approx(
        expected_generative_objective
    )
    assert metrics.sleep_moment_matching_loss >= 0.0
    assert metrics.sleep_moment_matching_mean_mse >= 0.0
    assert metrics.sleep_moment_matching_variance_mse >= 0.0
    assert torch.isfinite(
        torch.tensor(
            [
                metrics.generative_objective,
                metrics.recognition_objective,
                metrics.sleep_moment_matching_loss,
            ]
        )
    ).all()
