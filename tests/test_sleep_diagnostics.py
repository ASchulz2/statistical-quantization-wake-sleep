from __future__ import annotations

import math

import pytest
import torch

from statistical_wake_sleep.checkpointing import load_checkpoint, save_checkpoint
from statistical_wake_sleep.config import TrainingConfig
from statistical_wake_sleep.experiment.cli import parse_arguments
from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.paths import ExperimentPaths
from statistical_wake_sleep.models import WakeSleepModel
from statistical_wake_sleep.objectives import sleep_objective_terms
from statistical_wake_sleep.training import WakeSleepTrainer
from statistical_wake_sleep.training.sleep_diagnostics import SleepMomentEMA


def make_model() -> WakeSleepModel:
    torch.manual_seed(123)
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )
    logits = torch.tensor(
        [math.log(0.1), math.log(0.2), math.log(0.3), math.log(0.4)]
    )
    with torch.no_grad():
        model.generative.codebook.logits.copy_(logits)
    return model


def _manual_stratified_terms(
    model: WakeSleepModel,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    codebook = model.generative.codebook
    num_components = model.num_components

    if batch_size >= num_components:
        counts = torch.full(
            (num_components,),
            batch_size // num_components,
            dtype=torch.long,
        )
        remainder = batch_size % num_components
        if remainder:
            counts[torch.randperm(num_components, generator=generator)[:remainder]] += 1
        indices = torch.repeat_interleave(
            torch.arange(num_components),
            counts,
        )
        proposal = counts.to(codebook.means.dtype) / batch_size
        weights = codebook.prior_probs.detach()[indices] / proposal[indices]
    else:
        indices = torch.randperm(
            num_components,
            generator=generator,
        )[:batch_size]
        weights = num_components * codebook.prior_probs.detach()[indices]
        counts = torch.bincount(indices, minlength=num_components)

    with torch.no_grad():
        latent = codebook.sample_given_components(
            indices,
            generator=generator,
        )
        observations = model.generative.decoder.sample(
            latent,
            generator=generator,
        )

    posterior = model.recognition(observations)
    log_component = model.recognition.log_prob_component(
        observations,
        indices,
        posterior_parameters=posterior,
    )
    log_latent = model.recognition.log_prob_given_component(
        observations,
        latent,
        indices,
        posterior_parameters=posterior,
    )
    weights = weights.to(log_component.dtype)
    categorical = -(weights * log_component).mean()
    gaussian = -(weights * log_latent).mean()
    effective_sample_size = weights.sum().square() / weights.square().sum()

    return (
        categorical,
        gaussian,
        float((counts > 0).float().mean().item()),
        float((effective_sample_size / batch_size).clamp(max=1.0).item()),
    )


@pytest.mark.parametrize("batch_size", [9, 2])
def test_stratified_sleep_uses_unbiased_importance_weighting(
    batch_size: int,
) -> None:
    model = make_model()
    actual_generator = torch.Generator().manual_seed(7)
    expected_generator = torch.Generator().manual_seed(7)

    (
        expected_categorical,
        expected_gaussian,
        expected_coverage,
        expected_ess,
    ) = _manual_stratified_terms(
        model,
        batch_size,
        expected_generator,
    )
    actual = sleep_objective_terms(
        model,
        batch_size=batch_size,
        generator=actual_generator,
        component_sampling="stratified",
    )

    torch.testing.assert_close(
        actual.categorical_posterior_nll,
        expected_categorical,
    )
    torch.testing.assert_close(
        actual.conditional_gaussian_posterior_nll,
        expected_gaussian,
    )
    assert actual.diagnostics.component_coverage == pytest.approx(
        expected_coverage
    )
    assert actual.diagnostics.importance_weight_ess_fraction == pytest.approx(
        expected_ess
    )


def test_stratified_sleep_gradients_only_reach_recognition() -> None:
    model = make_model()
    terms = sleep_objective_terms(
        model,
        batch_size=8,
        generator=torch.Generator().manual_seed(19),
        component_sampling="stratified",
    )

    terms.total.backward()

    assert any(
        parameter.grad is not None
        for parameter in model.recognition_parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.generative_parameters()
    )


def test_sleep_moment_ema_separates_within_and_between_variance() -> None:
    tracker = SleepMomentEMA(
        num_components=2,
        latent_dim=1,
        decay=0.0,
        min_effective_mass=1.0,
        reference_batch_size=3,
    )
    values = tracker.update(
        component_indices=torch.tensor([0, 0, 1]),
        posterior_means=torch.tensor([[1.0], [3.0], [0.0]]),
        posterior_variances=torch.tensor([[0.5], [1.5], [2.0]]),
        codebook_means=torch.tensor([[2.0], [0.0]]),
        codebook_variances=torch.tensor([[1.0], [1.0]]),
    )

    assert values.mean_rmse == pytest.approx(0.0, abs=1e-12)
    assert values.log_variance_rmse == pytest.approx(math.log(2.0))
    assert values.component_coverage == 1.0
    assert values.recovered_within_variance == pytest.approx(1.5)
    assert values.recovered_between_variance == pytest.approx(0.5)


def test_sleep_moment_ema_preserves_unobserved_components_across_batches() -> None:
    tracker = SleepMomentEMA(
        num_components=2,
        latent_dim=1,
        decay=0.5,
        min_effective_mass=0.5,
        reference_batch_size=1,
    )
    tracker.update(
        component_indices=torch.tensor([0]),
        posterior_means=torch.tensor([[1.0]]),
        posterior_variances=torch.tensor([[0.5]]),
        codebook_means=torch.tensor([[1.0], [10.0]]),
        codebook_variances=torch.tensor([[0.5], [2.0]]),
    )
    values = tracker.update(
        component_indices=torch.tensor([1]),
        posterior_means=torch.tensor([[10.0]]),
        posterior_variances=torch.tensor([[2.0]]),
        codebook_means=torch.tensor([[1.0], [10.0]]),
        codebook_variances=torch.tensor([[0.5], [2.0]]),
    )

    assert values.component_coverage == 1.0
    assert values.mean_rmse == pytest.approx(0.0, abs=1e-12)
    assert tracker.num_updates == 2


def test_sleep_moment_ema_state_round_trip_preserves_values() -> None:
    tracker = SleepMomentEMA(
        num_components=2,
        latent_dim=2,
        decay=0.9,
        reference_batch_size=4,
    )
    inputs = (
        torch.tensor([0, 1, 0, 1]),
        torch.randn(4, 2),
        torch.rand(4, 2) + 0.1,
        torch.randn(2, 2),
        torch.rand(2, 2) + 0.1,
    )
    expected = tracker.update(*inputs)

    restored = SleepMomentEMA(
        num_components=2,
        latent_dim=2,
        decay=0.9,
        reference_batch_size=4,
    )
    restored.load_state_dict(tracker.state_dict())

    assert restored.num_updates == 1
    assert restored.values() == expected
    assert restored.update(*inputs) == tracker.update(*inputs)


def test_stratified_sleep_training_records_diagnostics() -> None:
    model = make_model()
    trainer = WakeSleepTrainer(
        model,
        TrainingConfig(
            sleep_component_sampling="stratified",
            sleep_diagnostics_reference_batch_size=5,
            seed=42,
            device="cpu",
        ),
    )
    observations = torch.randint(0, 2, (5, 12)).float()

    metrics = trainer.train_step(observations)

    assert metrics.sleep_batch_component_coverage == pytest.approx(1.0)
    assert 0.0 < metrics.sleep_importance_weight_ess_fraction <= 1.0
    assert metrics.sleep_ema_component_coverage == pytest.approx(1.0)
    assert math.isfinite(metrics.sleep_ema_mean_rmse)
    assert math.isfinite(metrics.sleep_ema_log_variance_rmse)
    assert trainer.sleep_moment_ema_state_dict()["num_updates"] == 1


def test_sleep_sampling_and_diagnostic_settings_are_exposed_in_cli() -> None:
    parsed = parse_arguments(
        [
            "--sleep-component-sampling",
            "stratified",
            "--sleep-diagnostics-decay",
            "0.95",
            "--sleep-diagnostics-min-effective-mass",
            "2.0",
        ]
    )

    assert parsed.options.sleep_component_sampling == "stratified"
    assert parsed.options.sleep_diagnostics_decay == pytest.approx(0.95)
    assert parsed.options.sleep_diagnostics_min_effective_mass == pytest.approx(2.0)


def test_stratified_sleep_configuration_has_distinct_run_path() -> None:
    options = ExperimentOptions(
        sleep_component_sampling="stratified",
        sleep_diagnostics_decay=0.95,
        sleep_diagnostics_min_effective_mass=2.0,
    )
    paths = ExperimentPaths.create(options, ExperimentSettings())

    assert "_sleep_stratified" in paths.checkpoint_dir.name
    assert "_sleepdiag_bs128_d0p95_mass2" in paths.checkpoint_dir.name


def test_nondefault_sleep_reference_batch_size_has_distinct_run_path() -> None:
    options = ExperimentOptions(sleep_component_sampling="standard")
    settings = ExperimentSettings(batch_size=256)
    paths = ExperimentPaths.create(options, settings)

    assert "_sleepdiag_bs256_d0p99_mass1" in paths.checkpoint_dir.name


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sleep_component_sampling": "invalid"},
        {"sleep_diagnostics_decay": 1.0},
        {"sleep_diagnostics_decay": -0.1},
        {"sleep_diagnostics_min_effective_mass": 0.0},
    ],
)
def test_training_config_rejects_invalid_sleep_diagnostics(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_sleep_diagnostic_ema_is_restored_from_checkpoint(
    tmp_path,
) -> None:
    trainer = WakeSleepTrainer(
        make_model(),
        TrainingConfig(
            sleep_diagnostics_reference_batch_size=5,
            seed=42,
            device="cpu",
        ),
    )
    observations = torch.randint(0, 2, (5, 12)).float()
    trainer.fit([observations], epochs=1)

    path = tmp_path / "sleep_ema.pt"
    save_checkpoint(path, trainer)
    saved = trainer.sleep_moment_ema_state_dict()

    resumed = WakeSleepTrainer(
        make_model(),
        TrainingConfig(
            sleep_diagnostics_reference_batch_size=5,
            seed=42,
            device="cpu",
        ),
    )
    load_checkpoint(path, resumed)
    restored = resumed.sleep_moment_ema_state_dict()

    assert restored["num_updates"] == saved["num_updates"]
    for key in (
        "mass_ema",
        "recovered_first_ema",
        "recovered_second_ema",
        "recovered_within_ema",
        "target_first_ema",
        "target_second_ema",
    ):
        torch.testing.assert_close(restored[key], saved[key])
