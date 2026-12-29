
import pytest

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.objectives import (
    GenerativeRegularizerWeights,
    ObjectiveConfig,
    RecognitionObjectiveWeights,
)


def test_default_experiment_settings():
    settings = ExperimentSettings()

    assert settings.seed == 42
    assert settings.batch_size == 128
    assert settings.num_components == 32
    assert settings.latent_dim == 2
    assert settings.recognition_architecture == "mlp"
    assert settings.decoder_architecture == "mlp"


def test_default_experiment_options():
    options = ExperimentOptions()

    assert options.wake_codebook_estimator == "sampled"
    assert options.learnable_prior
    assert options.warmup_epochs == 5
    assert options.warmup_reconstruction_weight == 1.0
    assert options.warmup_conditional_codebook_kl_weight == 0.05
    assert options.warmup_commitment_mse_weight == 0.05
    assert options.warmup_mutual_information_weight == 0.0


def test_analytic_estimator_is_independent_of_initialization_modes():
    options = ExperimentOptions(wake_codebook_estimator="analytic")
    assert options.wake_codebook_estimator == "analytic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resume": True, "restart": True},
        {"wake_codebook_estimator": "invalid"},
        {"codebook_update": "invalid"},
        {"online_moments_decay": 1.0},
        {"online_moments_decay": -0.1},
        {"online_moments_min_effective_mass": 0.0},
        {"online_moments_variance_epsilon": 0.0},
        {"epochs": 0},
        {"mutual_information_weight": float("nan")},
    ],
)
def test_invalid_experiment_options(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ExperimentOptions(**kwargs)


def test_posterior_estimator_is_valid():
    options = ExperimentOptions(wake_codebook_estimator="posterior")

    assert options.wake_codebook_estimator == "posterior"


def test_online_moments_configuration_is_valid():
    options = ExperimentOptions(
        codebook_update="online-moments",
        online_moments_decay=0.95,
        online_moments_min_effective_mass=2.0,
        online_moments_variance_epsilon=1e-5,
        wake_codebook_estimator="analytic",
    )

    assert options.codebook_update == "online-moments"
    assert options.online_moments_decay == 0.95
    assert options.wake_codebook_estimator == "analytic"


def test_fashion_mnist_is_a_supported_experiment_dataset():
    settings = ExperimentSettings(dataset="FashionMNIST")
    assert settings.dataset == "FashionMNIST"


def test_invalid_experiment_settings():
    with pytest.raises(ValueError, match="num_components"):
        ExperimentSettings(num_components=0)

    with pytest.raises(ValueError, match="learning_rate"):
        ExperimentSettings(learning_rate=0.0)

    with pytest.raises(ValueError, match="dataset must"):
        ExperimentSettings(dataset="not-a-dataset")

def test_convolutional_depth_settings_are_validated():
    settings = ExperimentSettings(
        recognition_architecture="conv",
        decoder_architecture="conv",
        recognition_conv_layers=4,
        decoder_conv_layers=3,
    )

    assert settings.recognition_conv_layers == 4
    assert settings.decoder_conv_layers == 3

    with pytest.raises(ValueError, match="recognition_conv_layers"):
        ExperimentSettings(
            recognition_architecture="conv",
            recognition_conv_layers=1,
        )

    with pytest.raises(ValueError, match="decoder_conv_layers"):
        ExperimentSettings(
            decoder_architecture="conv",
            decoder_conv_layers=0,
        )


def test_disabled_wake_estimator_is_valid():
    options = ExperimentOptions(
        wake_codebook_estimator="disabled",
        codebook_update="online-moments",
    )

    assert options.wake_codebook_estimator == "disabled"
    assert options.codebook_update == "online-moments"


def test_spatial_latent_dimension_is_derived_from_bottleneck_channels():
    settings = ExperimentSettings(dataset="CIFAR10")
    assert settings.latent_dim == 128
    assert settings.recognition_conv_channels[-1] == settings.latent_dim
    assert settings.decoder_conv_channels[0] == settings.latent_dim

    custom = ExperimentSettings(
        dataset="CIFAR10",
        recognition_conv_channels=(32, 64, 96),
        decoder_conv_channels=(64, 64, 32),
    )
    assert custom.latent_dim == 96

    with pytest.raises(ValueError, match="latent_dim"):
        ExperimentSettings(dataset="CIFAR10", latent_dim=2)

    with pytest.raises(ValueError, match="recognition bottleneck output channels"):
        ExperimentSettings(
            dataset="CIFAR10",
            latent_dim=128,
            recognition_conv_channels=(32, 64, 96),
            decoder_conv_channels=(128, 64, 32),
        )


def test_warmup_configuration_is_validated_and_inherits_main_mi_weight():
    options = ExperimentOptions(mutual_information_weight=0.25)
    assert options.warmup_mutual_information_weight == 0.25

    with pytest.raises(ValueError, match="warmup_epochs"):
        ExperimentOptions(warmup_epochs=-1)
    with pytest.raises(ValueError, match="warmup_commitment_mse_weight"):
        ExperimentOptions(warmup_commitment_mse_weight=-0.1)
    with pytest.raises(ValueError, match="warmup_reconstruction_weight"):
        ExperimentOptions(warmup_reconstruction_weight=float("nan"))

def test_default_experiment_options_have_default_objective_config():
    options = ExperimentOptions()

    assert options.objective_config == ObjectiveConfig()
    assert options.mutual_information_weight == 0.0


def test_legacy_mutual_information_weight_updates_objective_config():
    options = ExperimentOptions(mutual_information_weight=0.5)

    assert options.mutual_information_weight == 0.5
    assert (
        options.objective_config.recognition.mutual_information_reward
        == 0.5
    )


def test_nested_mutual_information_weight_is_preserved():
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.25,
        )
    )

    options = ExperimentOptions(objective_config=objective_config)

    assert options.mutual_information_weight == 0.25
    assert (
        options.objective_config.recognition.mutual_information_reward
        == 0.25
    )


def test_conflicting_mutual_information_weights_are_rejected():
    objective_config = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(
            mutual_information_reward=0.25,
        )
    )

    with pytest.raises(ValueError, match="conflicts"):
        ExperimentOptions(
            objective_config=objective_config,
            mutual_information_weight=0.5,
        )

def test_default_network_initialization_settings():
    settings = ExperimentSettings()

    assert settings.recognition_activation == "relu"
    assert settings.decoder_activation == "relu"

    assert settings.recognition_weight_init == "default"
    assert settings.decoder_weight_init == "default"

    assert settings.recognition_bias_init == "default"
    assert settings.decoder_bias_init == "default"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recognition_architecture": "invalid"},
        {"recognition_architecture": "conv", "observation_dim": 12},
        {"recognition_activation": "invalid"},
        {"decoder_activation": "invalid"},
        {"recognition_weight_init": "invalid"},
        {"decoder_output_weight_init": "invalid"},
        {"recognition_head_bias_init": "invalid"},
        {"decoder_bias_init": "invalid"},
        {"recognition_bias_value": float("nan")},
        {"decoder_output_bias_value": float("inf")},
        {"recognition_negative_slope": -0.1},
        {"decoder_negative_slope": float("nan")},
    ],
)
def test_invalid_network_initialization_settings(kwargs):
    with pytest.raises(ValueError):
        ExperimentSettings(**kwargs)


def test_convolutional_recognition_architecture_is_valid_for_mnist():
    settings = ExperimentSettings(recognition_architecture="conv")

    assert settings.recognition_architecture == "conv"


def test_convolutional_decoder_requires_mnist_observation_shape():
    settings = ExperimentSettings(decoder_architecture="conv")
    assert settings.decoder_architecture == "conv"

    with pytest.raises(ValueError, match="observation_dim=784"):
        ExperimentSettings(
            observation_dim=12,
            decoder_architecture="conv",
        )


def test_invalid_decoder_architecture_is_rejected():
    with pytest.raises(ValueError, match="decoder_architecture"):
        ExperimentSettings(decoder_architecture="invalid")


def test_spatial_codebook_allows_independent_component_count_and_grid():
    settings = ExperimentSettings(
        num_components=49,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    assert settings.codebook_structure == "spatial"

    with pytest.raises(ValueError, match="both convolutional"):
        ExperimentSettings(
            num_components=49,
            codebook_structure="spatial",
        )

    independent = ExperimentSettings(
        num_components=32,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    assert independent.num_components == 32
    assert independent.spatial_grid_size == 7

    custom = make_cifar10_settings(
        num_components=11,
        spatial_grid_size=4,
    )
    assert custom.num_components == 11
    assert custom.spatial_grid_size == 4
    assert custom.recognition_conv_channels == (32, 64, 128, 128)
    assert custom.decoder_conv_channels == (128, 128, 64, 32)

    non_power_of_two = make_cifar10_settings(
        num_components=11,
        spatial_grid_size=5,
    )
    assert non_power_of_two.recognition_conv_channels == (32, 64, 128, 128)
    assert non_power_of_two.decoder_conv_channels == (128, 128, 64, 32)


def test_pixelcnn_prior_requires_standard_sleep_sampling():
    with pytest.raises(ValueError, match="standard Sleep sampling"):
        ExperimentOptions(
            categorical_prior="pixelcnn",
            sleep_component_sampling="stratified",
        )


def test_pixelcnn_prior_rejects_factorized_categorical_regularizers():
    objective = ObjectiveConfig(
        recognition=RecognitionObjectiveWeights(categorical_prior_kl=0.1),
    )
    with pytest.raises(ValueError, match="categorical-prior KL"):
        ExperimentOptions(
            categorical_prior="pixelcnn",
            objective_config=objective,
        )

    objective = ObjectiveConfig(
        generative_regularizers=GenerativeRegularizerWeights(
            categorical_prior_uniform_kl=0.1,
        ),
    )
    with pytest.raises(ValueError, match="prior-uniform KL"):
        ExperimentOptions(
            categorical_prior="pixelcnn",
            objective_config=objective,
        )


def make_cifar10_settings(**overrides):
    values = {
        "dataset": "CIFAR10",
        "num_components": 64,
        "observation_dim": 3072,
        "recognition_architecture": "conv",
        "decoder_architecture": "conv",
        "codebook_structure": "spatial",
    }
    values.update(overrides)
    return ExperimentSettings(**values)


def test_cifar10_settings_select_rgb_observation_geometry():
    settings = make_cifar10_settings()

    assert settings.image_shape == (3, 32, 32)
    assert settings.observation_dim == 3072
    assert settings.num_components == 64
    assert settings.codebook_structure == "spatial"
    assert settings.recognition_architecture == "conv"
    assert settings.decoder_architecture == "conv"
    assert settings.observation_model == "discretized_logistic"
    assert settings.decoder_num_mixtures == 5


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"observation_dim": 784}, "observation_dim=3072"),
        ({"codebook_structure": "global"}, "requires a spatial codebook"),
        ({"recognition_architecture": "mlp"}, "requires convolutional"),
        ({"decoder_architecture": "mlp"}, "requires convolutional"),
        ({"observation_model": "bernoulli"}, "requires the discretized_logistic"),
    ],
)
def test_cifar10_settings_reject_incompatible_model_geometry(
    overrides,
    message,
):
    with pytest.raises(ValueError, match=message):
        make_cifar10_settings(**overrides)


@pytest.mark.parametrize("num_mixtures", [0, -1, True])
def test_experiment_settings_reject_invalid_logistic_mixture_count(num_mixtures):
    with pytest.raises(ValueError, match="decoder_num_mixtures"):
        ExperimentSettings(decoder_num_mixtures=num_mixtures)


def test_mnist_settings_retain_bernoulli_observation_defaults():
    settings = ExperimentSettings()

    assert settings.image_shape == (1, 28, 28)
    assert settings.observation_model == "bernoulli"


def test_cifar10_settings_resolve_rgb_defaults_without_explicit_geometry():
    settings = ExperimentSettings(dataset="CIFAR10")

    assert settings.num_components == 64
    assert settings.observation_dim == 3072
    assert settings.recognition_architecture == "conv"
    assert settings.decoder_architecture == "conv"
    assert settings.codebook_structure == "spatial"
    assert settings.spatial_grid_size == 8
    assert settings.recognition_conv_channels == (32, 64, 128)
    assert settings.decoder_conv_channels == (128, 64, 32)
    assert settings.observation_model == "discretized_logistic"
    assert settings.image_shape == (3, 32, 32)



@pytest.mark.parametrize("grid_size", [0, -1, True, 2.5])
def test_spatial_grid_size_must_be_a_positive_integer(grid_size):
    with pytest.raises(ValueError, match="spatial_grid_size"):
        make_cifar10_settings(spatial_grid_size=grid_size)


def test_spatial_grid_size_is_only_valid_for_spatial_codebooks():
    with pytest.raises(ValueError, match="only be set"):
        ExperimentSettings(spatial_grid_size=5)


def test_experiment_settings_resolve_and_validate_convolutional_channels():
    defaults = ExperimentSettings(dataset="CIFAR10")
    assert defaults.recognition_conv_channels == (32, 64, 128)
    assert defaults.decoder_conv_channels == (128, 64, 32)

    custom = ExperimentSettings(
        dataset="CIFAR10",
        spatial_grid_size=4,
        recognition_conv_channels=(48, 64, 96, 128),
        decoder_conv_channels=(128, 96, 64, 48),
    )
    assert custom.recognition_conv_channels == (48, 64, 96, 128)
    assert custom.decoder_conv_channels == (128, 96, 64, 48)

    with pytest.raises(ValueError, match="recognition_conv_channels"):
        ExperimentSettings(dataset="CIFAR10", recognition_conv_channels=(32,))
    with pytest.raises(ValueError, match="decoder_conv_channels"):
        ExperimentSettings(dataset="CIFAR10", decoder_conv_channels=(64,))
    with pytest.raises(ValueError, match="positive integers"):
        ExperimentSettings(
            dataset="CIFAR10",
            spatial_grid_size=4,
            recognition_conv_channels=(32, 64, 128, 0),
        )


def test_experiment_settings_validates_multiscale_block_options():
    settings = ExperimentSettings(
        dataset="CIFAR10",
        spatial_grid_size=4,
        recognition_convs_per_scale=2,
        recognition_conv_kernel_size=5,
        recognition_downsampling_mode="max_pool",
        decoder_convs_per_scale=3,
        decoder_conv_kernel_size=7,
        decoder_upsampling_mode="bilinear",
    )
    assert settings.recognition_convs_per_scale == 2
    assert settings.recognition_conv_kernel_size == 5
    assert settings.recognition_downsampling_mode == "max_pool"
    assert settings.decoder_convs_per_scale == 3
    assert settings.decoder_conv_kernel_size == 7
    assert settings.decoder_upsampling_mode == "bilinear"

    with pytest.raises(ValueError, match="positive odd integer"):
        ExperimentSettings(dataset="CIFAR10", recognition_conv_kernel_size=4)
    with pytest.raises(ValueError, match="positive odd integer"):
        ExperimentSettings(dataset="CIFAR10", decoder_conv_kernel_size=0)
