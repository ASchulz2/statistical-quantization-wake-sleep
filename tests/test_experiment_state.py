
import math
from dataclasses import asdict

import pytest

from statistical_wake_sleep.evaluation import ValidationMetrics
from statistical_wake_sleep.experiment.state import ExperimentState


def make_validation_metrics(
    wake_loss: float = 10.0,
    mutual_information: float = 1.0,
) -> ValidationMetrics:
    return ValidationMetrics(
        num_samples=100,
        num_batches=1,
        posterior_samples_per_observation=2,
        validation_wake_loss=wake_loss,
        reconstruction_nll=8.0,
        mean_posterior_entropy_nats=0.5,
        aggregate_posterior_entropy_nats=1.5,
        aggregate_posterior_perplexity=1.5,
        hard_components_used=2,
        hard_component_utilization=0.5,
        hard_component_counts=(50, 50),
        aggregate_posterior_probs=(0.5, 0.5),
        prior_entropy_nats=0.7,
        prior_perplexity=2.0,
        prior_probs=(0.5, 0.5),
        codebook_variance_min=0.1,
        codebook_variance_mean=1.0,
        codebook_variance_max=2.0,
        mutual_information_x_k_nats=mutual_information,
        aggregate_posterior_prior_kl_nats=0.1,
    )


def test_new_experiment_state_has_empty_history():
    state = ExperimentState()

    assert state.completed_epochs == 0
    assert state.best_epoch == 0
    assert state.best_mutual_information_epoch == 0
    assert state.best_validation_wake_loss == math.inf
    assert state.best_validation_mutual_information == -math.inf


def test_record_validation_updates_both_best_criteria():
    state = ExperimentState()

    assert state.record_validation(
        make_validation_metrics(10.0, 1.0),
        epoch=1,
    ) == (True, True)

    assert state.record_validation(
        make_validation_metrics(9.0, 0.8),
        epoch=2,
    ) == (True, False)

    assert state.record_validation(
        make_validation_metrics(11.0, 1.2),
        epoch=3,
    ) == (False, True)

    assert state.best_epoch == 2
    assert state.best_validation_wake_loss == 9.0

    assert state.best_mutual_information_epoch == 3
    assert state.best_validation_mutual_information == 1.2
    assert state.completed_epochs == 3


def test_record_validation_requires_consecutive_epochs():
    state = ExperimentState()

    with pytest.raises(ValueError, match="consecutively"):
        state.record_validation(
            make_validation_metrics(),
            epoch=2,
        )


def test_checkpoint_metadata_round_trip():
    original = ExperimentState()

    original.record_validation(
        make_validation_metrics(10.0, 1.0),
        epoch=1,
    )
    original.record_validation(
        make_validation_metrics(9.0, 1.2),
        epoch=2,
    )

    config = {"dataset": "MNIST", "seed": 42}
    extra_state = original.to_checkpoint_extra_state(config)

    restored = ExperimentState.from_checkpoint(
        extra_state,
        completed_epochs=2,
    )

    assert restored.validation_history == original.validation_history
    assert restored.best_epoch == original.best_epoch
    assert restored.best_mutual_information_epoch == (
        original.best_mutual_information_epoch
    )
    assert restored.best_validation_wake_loss == (
        original.best_validation_wake_loss
    )
    assert restored.best_validation_mutual_information == (
        original.best_validation_mutual_information
    )
    assert restored.start_epoch == 2


def test_checkpoint_state_recovers_best_mi_for_older_metadata():
    state = ExperimentState.from_checkpoint(
        {
            "validation_history": [
                {
                    **asdict(make_validation_metrics(10.0, 0.8))
                },
                {
                    **asdict(make_validation_metrics(9.0, 1.3))
                },
            ],
            "best_validation_wake_loss": 9.0,
            "best_epoch": 2,
        },
        completed_epochs=2,
    )

    assert state.best_mutual_information_epoch == 2
    assert state.best_validation_mutual_information == 1.3


def test_checkpoint_state_rejects_mismatched_history_length():
    with pytest.raises(ValueError, match="does not match"):
        ExperimentState.from_checkpoint(
            {"validation_history": []},
            completed_epochs=2,
        )
