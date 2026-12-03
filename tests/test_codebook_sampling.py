import torch

from statistical_wake_sleep.models.codebook import StatisticalCodebook


def test_sample_components_has_correct_shape_and_range():
    codebook = StatisticalCodebook(num_components=4, latent_dim=2)

    indices = codebook.sample_components(100)

    assert indices.shape == (100,)
    assert indices.dtype == torch.long
    assert torch.all(indices >= 0)
    assert torch.all(indices < 4)


def test_sample_given_components_has_correct_shape():
    codebook = StatisticalCodebook(num_components=4, latent_dim=3)
    indices = torch.tensor([0, 1, 2, 3])

    samples = codebook.sample_given_components(indices)

    assert samples.shape == (4, 3)


def test_sample_returns_indices_and_latent_vectors():
    codebook = StatisticalCodebook(num_components=5, latent_dim=2)

    indices, samples = codebook.sample(32)

    assert indices.shape == (32,)
    assert samples.shape == (32, 2)


def test_sampling_is_reproducible_with_generator():
    codebook = StatisticalCodebook(num_components=4, latent_dim=2)

    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    indices_1, samples_1 = codebook.sample(20, generator=generator_1)
    indices_2, samples_2 = codebook.sample(20, generator=generator_2)

    assert torch.equal(indices_1, indices_2)
    assert torch.equal(samples_1, samples_2)


def test_gaussian_sampling_supports_gradients():
    codebook = StatisticalCodebook(num_components=3, latent_dim=2)
    indices = torch.tensor([0, 1, 2, 1])

    samples = codebook.sample_given_components(indices)
    loss = samples.square().mean()
    loss.backward()

    assert codebook.means.grad is not None
    assert codebook.raw_variances.grad is not None
    assert torch.isfinite(codebook.means.grad).all()
    assert torch.isfinite(codebook.raw_variances.grad).all()


def test_zero_samples_are_supported():
    codebook = StatisticalCodebook(num_components=3, latent_dim=2)

    indices, samples = codebook.sample(0)

    assert indices.shape == (0,)
    assert samples.shape == (0, 2)