
import torch

from statistical_wake_sleep.models.generative import GenerativeModel


def make_model():
    return GenerativeModel(
        num_components=4,
        latent_dim=2,
        observation_dim=10,
        decoder_hidden_dims=(16, 16),
    )


def test_generative_model_output_shape():
    model = make_model()

    logits = model(torch.randn(8, 2))

    assert logits.shape == (8, 10)


def test_log_joint_terms_have_correct_shapes():
    model = make_model()

    x = torch.bernoulli(torch.full((8, 10), 0.5))
    z = torch.randn(8, 2)
    k = torch.randint(0, 4, (8,))

    terms = model.log_joint_terms(x, z, k)

    assert len(terms) == 3
    assert all(term.shape == (8,) for term in terms)


def test_log_joint_equals_sum_of_individual_terms():
    model = make_model()

    x = torch.bernoulli(torch.full((8, 10), 0.5))
    z = torch.randn(8, 2)
    k = torch.randint(0, 4, (8,))

    terms = model.log_joint_terms(x, z, k)
    actual = model.log_joint(x, z, k)

    expected = terms[0] + terms[1] + terms[2]

    assert torch.allclose(actual, expected)


def test_joint_uses_conditional_not_mixture_density():
    model = make_model()

    x = torch.bernoulli(torch.full((5, 10), 0.5))
    z = torch.randn(5, 2)
    k = torch.randint(0, 4, (5,))

    actual = model.log_joint(x, z, k)

    expected = (
        model.codebook.log_prior(k)
        + model.codebook.log_prob_given_component(z, k)
        + model.decoder.log_prob(x, z)
    )

    assert torch.allclose(actual, expected)


def test_sample_latents_shapes():
    model = make_model()

    k, z = model.sample_latents(32)

    assert k.shape == (32,)
    assert z.shape == (32, 2)


def test_sample_observations_shapes_and_values():
    model = make_model()

    k, z, x = model.sample_observations(32)

    assert k.shape == (32,)
    assert z.shape == (32, 2)
    assert x.shape == (32, 10)
    assert torch.all((x == 0) | (x == 1))


def test_generative_parameters_receive_gradients():
    model = make_model()

    x = torch.bernoulli(torch.full((8, 10), 0.5))
    z = torch.randn(8, 2)
    k = torch.randint(0, 4, (8,))

    loss = -model.log_joint(x, z, k).mean()
    loss.backward()

    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_sampling_is_reproducible():
    model = make_model()

    generator_1 = torch.Generator().manual_seed(42)
    generator_2 = torch.Generator().manual_seed(42)

    samples_1 = model.sample_observations(16, generator=generator_1)
    samples_2 = model.sample_observations(16, generator=generator_2)

    for first, second in zip(samples_1, samples_2, strict=True):
        assert torch.equal(first, second)
