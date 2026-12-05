import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from statistical_wake_sleep.evaluation.associations import (
    evaluate_component_digit_associations,
)
from statistical_wake_sleep.models import WakeSleepModel


@pytest.fixture
def model():
    torch.manual_seed(42)
    return WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )


@pytest.fixture
def labeled_loader():
    observations = torch.zeros(5, 12)
    observations[:, 0] = torch.arange(5)

    labels = torch.tensor([0, 1, 1, 2, 2])

    return DataLoader(
        TensorDataset(observations, labels),
        batch_size=2,
        shuffle=False,
    )


def test_component_digit_contingency_counts(
    model,
    labeled_loader,
    monkeypatch,
):
    probabilities = torch.tensor(
        [
            [0.1, 0.1, 0.7, 0.1],
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.8, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.1],
        ]
    )

    monkeypatch.setattr(
        model.recognition,
        "component_probs",
        lambda x: probabilities[x[:, 0].long()],
    )

    result = evaluate_component_digit_associations(
        model,
        labeled_loader,
    )

    expected = torch.tensor(
        [
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )

    assert result.num_samples == 5
    torch.testing.assert_close(result.counts, expected)
    torch.testing.assert_close(
        result.component_counts,
        torch.tensor([1, 1, 3, 0]),
    )
    torch.testing.assert_close(
        result.digit_counts,
        torch.tensor([1, 2, 2, 0, 0, 0, 0, 0, 0, 0]),
    )


def test_component_digit_normalizations(
    model,
    labeled_loader,
    monkeypatch,
):
    probabilities = torch.tensor(
        [
            [0.1, 0.1, 0.7, 0.1],
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.8, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.1],
        ]
    )

    monkeypatch.setattr(
        model.recognition,
        "component_probs",
        lambda x: probabilities[x[:, 0].long()],
    )

    result = evaluate_component_digit_associations(
        model,
        labeled_loader,
    )

    torch.testing.assert_close(
        result.digit_given_component[2],
        torch.tensor([1 / 3, 1 / 3, 1 / 3, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float64),
    )

    torch.testing.assert_close(
        result.digit_given_component[3],
        torch.zeros(10, dtype=torch.float64),
    )

    torch.testing.assert_close(
        result.component_given_digit[:, 1],
        torch.tensor([0.5, 0.0, 0.5, 0.0], dtype=torch.float64),
    )

    torch.testing.assert_close(
        result.component_given_digit.sum(dim=0)[:3],
        torch.ones(3, dtype=torch.float64),
    )


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_association_evaluation_restores_model_mode(
    model,
    labeled_loader,
    initial_training_mode,
):
    model.train(initial_training_mode)

    evaluate_component_digit_associations(model, labeled_loader)

    assert model.training is initial_training_mode


def test_association_evaluation_does_not_create_gradients(
    model,
    labeled_loader,
):
    evaluate_component_digit_associations(model, labeled_loader)

    assert all(parameter.grad is None for parameter in model.parameters())


def test_association_evaluation_rejects_empty_loader(model):
    with pytest.raises(ValueError, match="no batches"):
        evaluate_component_digit_associations(model, [])


def test_association_evaluation_rejects_invalid_labels(model):
    observations = torch.zeros(2, 12)
    labels = torch.tensor([0, 10])

    loader = DataLoader(
        TensorDataset(observations, labels),
        batch_size=2,
    )

    with pytest.raises(ValueError, match="Labels must lie"):
        evaluate_component_digit_associations(model, loader)


def test_association_evaluation_requires_labels(model):
    observations = torch.zeros(2, 12)

    with pytest.raises(TypeError, match="observation and label"):
        evaluate_component_digit_associations(
            model,
            [observations],
        )