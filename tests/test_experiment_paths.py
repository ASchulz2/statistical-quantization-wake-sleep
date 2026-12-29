
from pathlib import Path

from statistical_wake_sleep.experiment.config import (
    ExperimentOptions,
    ExperimentSettings,
)
from statistical_wake_sleep.experiment.paths import ExperimentPaths
from statistical_wake_sleep.objectives import (
    ObjectiveConfig,
    SleepLossWeights,
)


def test_default_experiment_paths_preserve_existing_names():
    paths = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )

    assert paths.checkpoint_dir == Path(
        "checkpoints/mnist_ws_seed42_warmup5_1_0p05_0p05_0"
    )
    assert paths.latest.name == "latest.pt"
    assert paths.best_wake.name == "best.pt"
    assert paths.best_soft_commitment.name == "best_soft_commitment.pt"
    assert paths.best_reconstruction_nll.name == "best_reconstruction_nll.pt"
    assert paths.history.name == "history.json"
    assert paths.warmup_latest == paths.checkpoint_dir / "warmup" / "latest.pt"
    assert paths.warmup_history == paths.checkpoint_dir / "warmup" / "history.json"
    assert paths.warmup_latest in paths.checkpoint_files
    assert paths.best_soft_commitment in paths.checkpoint_files
    assert paths.best_reconstruction_nll in paths.checkpoint_files


def test_analytic_estimator_has_distinct_path_without_staged_initialization():
    paths = ExperimentPaths.create(
        ExperimentOptions(
            wake_codebook_estimator="analytic",
        ),
        ExperimentSettings(),
    )

    assert paths.checkpoint_dir.name == "mnist_ws_seed42_wake_analytic_warmup5_1_0p05_0p05_0"


def test_online_moments_hyperparameters_are_part_of_experiment_path():
    options = ExperimentOptions(
        codebook_update="online-moments",
        online_moments_decay=0.95,
        online_moments_min_effective_mass=2.0,
        online_moments_variance_epsilon=1e-5,
    )
    paths = ExperimentPaths.create(options, ExperimentSettings())

    assert paths.checkpoint_dir.name == (
        "mnist_ws_seed42_warmup5_1_0p05_0p05_0_codebook_online_bs128_d0p95_mass2_vareps1e-05"
    )



def test_warmup_hyperparameters_are_part_of_experiment_path():
    defaults = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )
    changed = ExperimentPaths.create(
        ExperimentOptions(
            warmup_epochs=8,
            warmup_reconstruction_weight=2.0,
            warmup_conditional_codebook_kl_weight=0.1,
            warmup_commitment_mse_weight=0.2,
            warmup_mutual_information_weight=0.5,
        ),
        ExperimentSettings(),
    )
    assert defaults.checkpoint_dir != changed.checkpoint_dir
    assert "_warmup8_2_0p1_0p2_0p5" in changed.checkpoint_dir.name


def test_spatial_latent_dimension_is_part_of_experiment_path():
    options = ExperimentOptions()
    settings = ExperimentSettings(dataset="CIFAR10")
    paths = ExperimentPaths.create(options, settings)
    assert "_d128" in paths.checkpoint_dir.name

def test_checkpoint_files_include_temporary_paths():
    paths = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )

    assert paths.latest.with_name("latest.pt.tmp") in paths.checkpoint_files
    assert paths.history.with_name("history.json.tmp") in paths.checkpoint_files

def test_disabled_wake_estimator_has_distinct_experiment_path():
    paths = ExperimentPaths.create(
        ExperimentOptions(
            wake_codebook_estimator="disabled",
            codebook_update="online-moments",
        ),
        ExperimentSettings(),
    )

    assert "wake_disabled" in paths.checkpoint_dir.name

def test_custom_network_initialization_has_distinct_experiment_path():
    options = ExperimentOptions(
        mutual_information_weight=1.0,
    )

    leaky_relu_settings = ExperimentSettings(
        recognition_activation="leaky_relu",
        recognition_negative_slope=0.2,
        recognition_weight_init="kaiming_normal",
        recognition_bias_init="zeros",
    )

    gelu_settings = ExperimentSettings(
        decoder_activation="gelu",
        decoder_weight_init="xavier_normal",
        decoder_bias_init="zeros",
    )

    leaky_paths = ExperimentPaths.create(options, leaky_relu_settings)
    gelu_paths = ExperimentPaths.create(options, gelu_settings)

    assert leaky_paths.checkpoint_dir != gelu_paths.checkpoint_dir
    assert leaky_paths.checkpoint_dir.name.endswith("_netcfg_4bd104edde")
    assert "_netcfg_" in gelu_paths.checkpoint_dir.name


def test_network_configuration_path_is_deterministic():
    options = ExperimentOptions()

    settings = ExperimentSettings(
        recognition_activation="leaky_relu",
        recognition_negative_slope=0.2,
        recognition_weight_init="kaiming_normal",
        recognition_bias_init="zeros",
    )

    first = ExperimentPaths.create(options, settings)
    second = ExperimentPaths.create(options, settings)

    assert first.checkpoint_dir == second.checkpoint_dir


def test_convolutional_depth_changes_experiment_path():
    options = ExperimentOptions()
    defaults = ExperimentSettings(dataset="CIFAR10")
    deeper = ExperimentSettings(
        dataset="CIFAR10",
        recognition_conv_layers=4,
        decoder_conv_layers=3,
    )

    default_path = ExperimentPaths.create(options, defaults)
    deeper_path = ExperimentPaths.create(options, deeper)

    assert default_path.checkpoint_dir != deeper_path.checkpoint_dir
    assert "_netcfg_" not in default_path.checkpoint_dir.name
    assert "_netcfg_" in deeper_path.checkpoint_dir.name


def test_default_network_configuration_has_no_path_suffix():
    paths = ExperimentPaths.create(
        ExperimentOptions(),
        ExperimentSettings(),
    )

    assert "_netcfg_" not in paths.checkpoint_dir.name
    assert paths.checkpoint_dir == Path("checkpoints/mnist_ws_seed42_warmup5_1_0p05_0p05_0")



def test_fashion_mnist_pixelcnn_paths_are_dataset_specific():
    settings = ExperimentSettings(
        dataset="FashionMNIST",
        num_components=49,
        recognition_architecture="conv",
        decoder_architecture="conv",
        codebook_structure="spatial",
    )
    options = ExperimentOptions(
        categorical_prior="pixelcnn",
        mutual_information_weight=0.5,
        wake_codebook_estimator="analytic",
    )
    paths = ExperimentPaths.create(options, settings)

    assert paths.checkpoint_dir.name.startswith(
        "fashion_mnist_ws_seed42_spatial_codebook_pixelcnn"
    )


def test_cifar10_pixelcnn_paths_are_dataset_specific():
    settings = ExperimentSettings(dataset="CIFAR10")
    options = ExperimentOptions(
        categorical_prior="pixelcnn",
        mutual_information_weight=0.5,
        wake_codebook_estimator="analytic",
    )
    paths = ExperimentPaths.create(options, settings)

    assert paths.checkpoint_dir.name.startswith(
        "cifar10_ws_seed42_spatial_codebook_pixelcnn"
    )
    assert "fashion_mnist" not in paths.checkpoint_dir.name



def test_custom_spatial_components_and_grid_have_distinct_checkpoint_paths():
    options = ExperimentOptions(categorical_prior="pixelcnn")
    defaults = ExperimentSettings(dataset="CIFAR10")
    custom_components = ExperimentSettings(
        dataset="CIFAR10",
        num_components=49,
    )
    custom_grid = ExperimentSettings(
        dataset="CIFAR10",
        spatial_grid_size=5,
    )
    custom_both = ExperimentSettings(
        dataset="CIFAR10",
        num_components=49,
        spatial_grid_size=5,
    )

    default_path = ExperimentPaths.create(options, defaults).checkpoint_dir
    components_path = ExperimentPaths.create(
        options,
        custom_components,
    ).checkpoint_dir
    grid_path = ExperimentPaths.create(options, custom_grid).checkpoint_dir
    both_path = ExperimentPaths.create(options, custom_both).checkpoint_dir

    assert len({default_path, components_path, grid_path, both_path}) == 4
    assert "_m49_g8" in components_path.name
    assert "_m64_g5" in grid_path.name
    assert "_m49_g5" in both_path.name


def test_sleep_moment_matching_weights_have_distinct_checkpoint_paths():
    settings = ExperimentSettings()
    default_paths = ExperimentPaths.create(ExperimentOptions(), settings)
    moment_options = ExperimentOptions(
        objective_config=ObjectiveConfig(
            sleep=SleepLossWeights(
                moment_matching=0.1,
                moment_matching_variance_weight=2.0,
            )
        )
    )
    moment_paths = ExperimentPaths.create(moment_options, settings)

    assert default_paths.checkpoint_dir.name == "mnist_ws_seed42_warmup5_1_0p05_0p05_0"
    assert moment_paths.checkpoint_dir.name.endswith(
        "_sleepmm_0p1_var2"
    )
