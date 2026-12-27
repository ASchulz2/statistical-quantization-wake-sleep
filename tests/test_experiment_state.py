
import math
from dataclasses import asdict

import pytest

from statistical_wake_sleep.evaluation import ValidationMetrics
from statistical_wake_sleep.experiment.state import ExperimentState


def make_validation_metrics(
    wake_loss: float = 10.0,
    mutual_information: float = 1.0,
    reconstruction_nll: float = 8.0,
    soft_commitment: float = 0.1,
) -> ValidationMetrics:
    return ValidationMetrics(
        num_samples=100,
        num_batches=1,
        posterior_samples_per_observation=2,
        validation_wake_loss=wake_loss,
        reconstruction_nll=reconstruction_nll,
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
        recognition_soft_commitment_mse_per_dimension=soft_commitment,
    )


def test_new_experiment_state_has_empty_history():
    state = ExperimentState()

    assert state.completed_epochs == 0
    assert state.epoch_runtime_seconds == []
    assert state.best_epoch == 0
    assert state.best_mutual_information_epoch == 0
    assert state.best_soft_commitment_epoch == 0
    assert state.best_reconstruction_nll_epoch == 0
    assert state.best_validation_wake_loss == math.inf
    assert (
        state.best_validation_soft_commitment_mse_per_dimension
        == math.inf
    )
    assert state.best_validation_reconstruction_nll == math.inf
    assert state.best_validation_mutual_information == -math.inf


def test_record_validation_updates_all_independent_best_criteria():
    state = ExperimentState()

    assert state.record_validation(
        make_validation_metrics(
            10.0, 1.0, reconstruction_nll=8.0, soft_commitment=0.4
        ),
        epoch=1,
    ) == (True, True, True, True)

    assert state.record_validation(
        make_validation_metrics(
            9.0, 0.8, reconstruction_nll=8.5, soft_commitment=0.3
        ),
        epoch=2,
    ) == (True, False, True, False)

    assert state.record_validation(
        make_validation_metrics(
            11.0, 1.2, reconstruction_nll=7.0, soft_commitment=0.35
        ),
        epoch=3,
    ) == (False, True, False, True)

    assert state.best_epoch == 2
    assert state.best_validation_wake_loss == 9.0

    assert state.best_mutual_information_epoch == 3
    assert state.best_validation_mutual_information == 1.2

    assert state.best_soft_commitment_epoch == 2
    assert (
        state.best_validation_soft_commitment_mse_per_dimension == 0.3
    )

    assert state.best_reconstruction_nll_epoch == 3
    assert state.best_validation_reconstruction_nll == 7.0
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
        runtime_seconds=3.25,
    )
    original.record_validation(
        make_validation_metrics(9.0, 1.2),
        epoch=2,
        runtime_seconds=5.5,
    )

    config = {"dataset": "MNIST", "seed": 42}
    extra_state = original.to_checkpoint_extra_state(config)

    restored = ExperimentState.from_checkpoint(
        extra_state,
        completed_epochs=2,
    )

    assert restored.validation_history == original.validation_history
    assert restored.epoch_runtime_seconds == [3.25, 5.5]
    assert restored.best_epoch == original.best_epoch
    assert restored.best_mutual_information_epoch == (
        original.best_mutual_information_epoch
    )
    assert restored.best_soft_commitment_epoch == (
        original.best_soft_commitment_epoch
    )
    assert restored.best_reconstruction_nll_epoch == (
        original.best_reconstruction_nll_epoch
    )
    assert restored.best_validation_wake_loss == (
        original.best_validation_wake_loss
    )
    assert (
        restored.best_validation_soft_commitment_mse_per_dimension
        == original.best_validation_soft_commitment_mse_per_dimension
    )
    assert restored.best_validation_reconstruction_nll == (
        original.best_validation_reconstruction_nll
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
                    **asdict(
                        make_validation_metrics(
                            10.0,
                            0.8,
                            reconstruction_nll=8.5,
                            soft_commitment=0.4,
                        )
                    )
                },
                {
                    **asdict(
                        make_validation_metrics(
                            9.0,
                            1.3,
                            reconstruction_nll=8.1,
                            soft_commitment=0.2,
                        )
                    )
                },
            ],
            "best_validation_wake_loss": 9.0,
            "best_epoch": 2,
        },
        completed_epochs=2,
    )

    assert state.epoch_runtime_seconds == [None, None]
    assert state.best_mutual_information_epoch == 2
    assert state.best_validation_mutual_information == 1.3
    assert state.best_soft_commitment_epoch == 2
    assert (
        state.best_validation_soft_commitment_mse_per_dimension == 0.2
    )
    assert state.best_reconstruction_nll_epoch == 2
    assert state.best_validation_reconstruction_nll == 8.1


@pytest.mark.parametrize(
    ("field", "value", "error", "match"),
    [
        (
            "recognition_soft_commitment_mse_per_dimension",
            None,
            ValueError,
            "soft commitment is unavailable",
        ),
        (
            "recognition_soft_commitment_mse_per_dimension",
            float("nan"),
            FloatingPointError,
            "soft commitment is not finite",
        ),
        (
            "reconstruction_nll",
            float("inf"),
            FloatingPointError,
            "reconstruction NLL is not finite",
        ),
    ],
)
def test_record_validation_rejects_invalid_selection_metrics(
    field,
    value,
    error,
    match,
):
    from dataclasses import replace

    metrics = replace(make_validation_metrics(), **{field: value})

    with pytest.raises(error, match=match):
        ExperimentState().record_validation(metrics, epoch=1)


def test_checkpoint_state_rejects_mismatched_runtime_history():
    with pytest.raises(ValueError, match="epoch_runtime_seconds length"):
        ExperimentState.from_checkpoint(
            {
                "validation_history": [
                    asdict(make_validation_metrics())
                ],
                "epoch_runtime_seconds": [],
            },
            completed_epochs=1,
        )


def test_record_validation_rejects_invalid_runtime():
    with pytest.raises(FloatingPointError, match="runtime_seconds"):
        ExperimentState().record_validation(
            make_validation_metrics(),
            epoch=1,
            runtime_seconds=-1.0,
        )


def test_checkpoint_state_rejects_mismatched_history_length():
    with pytest.raises(ValueError, match="does not match"):
        ExperimentState.from_checkpoint(
            {"validation_history": []},
            completed_epochs=2,
        )
