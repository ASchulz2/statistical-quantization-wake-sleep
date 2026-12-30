from __future__ import annotations

import torch

from statistical_wake_sleep.evaluation import (
    evaluate_component_digit_associations,
    plot_generations,
    plot_shared_latent_posterior_maps,
)
from statistical_wake_sleep.models import WakeSleepModel


def make_shared_model() -> WakeSleepModel:
    return WakeSleepModel(
        num_components=5,
        latent_dim=16,
        observation_dim=784,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
        categorical_prior="pixelcnn",
        prior_hidden_channels=8,
        prior_layers=2,
        image_shape=(1, 28, 28),
        spatial_grid_size=7,
        recognition_conv_channels=(8, 8, 16),
        decoder_conv_channels=(16, 8, 8),
        shared_latent=True,
        shared_conditioning_layers=2,
    )


def test_component_associations_marginalize_shared_posterior() -> None:
    torch.manual_seed(1401)
    model = make_shared_model()
    observations = torch.rand(3, 784)
    labels = torch.tensor([2, 0, 9])
    num_posterior_samples = 4
    seed = 1402

    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        model.eval()
        context = model.recognition.encode_shared_context(observations)
        probability_sum = None
        for _ in range(num_posterior_samples):
            shared_latents = model.recognition.sample_shared_from_context(
                context,
                generator=generator,
            )
            conditional_probabilities = model.recognition.component_probs(
                observations,
                shared_latents=shared_latents,
            )
            probability_sum = (
                conditional_probabilities
                if probability_sum is None
                else probability_sum + conditional_probabilities
            )
        assert probability_sum is not None
        marginal_probabilities = probability_sum / num_posterior_samples

    flat_assignments = marginal_probabilities.reshape(
        -1,
        model.num_components,
    ).argmax(dim=-1)
    flat_labels = labels.repeat_interleave(model.num_latent_positions)
    expected_counts = torch.bincount(
        flat_assignments * 10 + flat_labels,
        minlength=model.num_components * 10,
    ).reshape(model.num_components, 10)

    model.train()
    actual = evaluate_component_digit_associations(
        model,
        [(observations, labels)],
        num_shared_latent_samples=num_posterior_samples,
        seed=seed,
    )
    repeated = evaluate_component_digit_associations(
        model,
        [(observations, labels)],
        num_shared_latent_samples=num_posterior_samples,
        seed=seed,
    )

    torch.testing.assert_close(actual.counts, expected_counts.cpu())
    torch.testing.assert_close(repeated.counts, actual.counts)
    assert actual.num_samples == observations.shape[0] * model.num_latent_positions
    assert model.training


def test_shared_latent_posterior_plot_is_created_and_restores_model_mode(
    tmp_path,
) -> None:
    torch.manual_seed(1403)
    model = make_shared_model()
    observations = torch.rand(3, 784)
    labels = torch.tensor([1, 5, 8])
    output_path = tmp_path / "shared_latent_posterior.png"

    model.train()
    result = plot_shared_latent_posterior_maps(
        model,
        [(observations, labels)],
        output_path,
        num_images=2,
        num_channels=3,
        device="cpu",
        checkpoint_label="test checkpoint",
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert model.training

def test_component_associations_preserve_non_shared_model_path() -> None:
    torch.manual_seed(1404)
    model = WakeSleepModel(
        num_components=4,
        latent_dim=2,
        observation_dim=12,
        decoder_hidden_dims=(8,),
        recognition_hidden_dims=(8,),
    )
    observations = torch.randint(0, 2, (5, 12)).float()
    labels = torch.tensor([0, 1, 2, 3, 4])

    result = evaluate_component_digit_associations(
        model,
        [(observations, labels)],
    )

    assert result.num_samples == observations.shape[0]
    assert int(result.counts.sum()) == observations.shape[0]
    assert model.training

def test_shared_latent_generation_plot_uses_joint_prior_sampler(
    tmp_path,
    monkeypatch,
) -> None:
    torch.manual_seed(1405)
    model = make_shared_model()
    output_path = tmp_path / "shared_latent_generations.png"
    sampled_observations = torch.rand(2, 784)
    calls = []

    def sample_prior_joint(num_samples, *, generator=None):
        calls.append((num_samples, generator is not None))
        shared_latents = torch.zeros(num_samples, 7, 7, model.latent_dim)
        component_indices = torch.zeros(
            num_samples,
            model.num_latent_positions,
            dtype=torch.long,
        )
        latent_vectors = torch.zeros_like(shared_latents)
        return (
            shared_latents,
            component_indices,
            latent_vectors,
            sampled_observations,
        )

    def sample_prior_must_not_be_used(*args, **kwargs):
        raise AssertionError(
            "Shared-latent plots must call sample_prior_joint()."
        )

    monkeypatch.setattr(model, "sample_prior_joint", sample_prior_joint)
    monkeypatch.setattr(model, "sample_prior", sample_prior_must_not_be_used)

    model.train()
    result = plot_generations(
        model,
        output_path,
        num_images=2,
        columns=2,
        seed=1406,
        device="cpu",
    )

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert calls == [(2, True)]
    assert model.training

