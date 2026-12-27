
import pytest

from statistical_wake_sleep.training import (
    EpochMetricAccumulator,
    StepMetrics,
)


def test_epoch_accumulator_uses_sample_weighted_means():
    accumulator = EpochMetricAccumulator()

    accumulator.update(
        StepMetrics(
            wake_loss=10.0,
            sleep_loss=4.0,
            batch_size=3,
            recognition_categorical_prior_kl=0.2,
            generative_objective=7.0,
            recognition_objective=4.0,
            sleep_moment_matching_loss=2.0,
        )
    )
    accumulator.update(
        StepMetrics(
            wake_loss=20.0,
            sleep_loss=8.0,
            batch_size=2,
            recognition_categorical_prior_kl=0.7,
            generative_objective=13.0,
            recognition_objective=8.0,
            sleep_moment_matching_loss=6.0,
        )
    )

    result = accumulator.finalize(epoch=1)

    assert result.epoch == 1
    assert result.num_samples == 5
    assert result.num_batches == 2

    assert result.wake_loss == pytest.approx(14.0)
    assert result.sleep_loss == pytest.approx(5.6)
    assert result.recognition_categorical_prior_kl == pytest.approx(0.4)
    assert result.generative_objective == pytest.approx(9.4)
    assert result.recognition_objective == pytest.approx(5.6)
    assert result.sleep_moment_matching_loss == pytest.approx(3.6)


def test_epoch_accumulator_rejects_empty_epoch():
    accumulator = EpochMetricAccumulator()

    with pytest.raises(ValueError, match="empty epoch"):
        accumulator.finalize(epoch=1)


def test_epoch_accumulator_rejects_invalid_batch_size():
    accumulator = EpochMetricAccumulator()

    metrics = StepMetrics(
        wake_loss=1.0,
        sleep_loss=1.0,
        batch_size=0,
    )

    with pytest.raises(ValueError, match="batch_size"):
        accumulator.update(metrics)


@pytest.mark.parametrize("epoch", [0, -1, True, 1.5])
def test_epoch_accumulator_rejects_invalid_epoch(epoch):
    accumulator = EpochMetricAccumulator()
    accumulator.update(
        StepMetrics(wake_loss=1.0, sleep_loss=1.0, batch_size=1)
    )

    with pytest.raises(ValueError, match="epoch"):
        accumulator.finalize(epoch)
