$ErrorActionPreference = "Stop"

# Run the two codebook-update variants with identical CIFAR-10/model settings.
# These are fresh experiments with separate checkpoint roots, not resumes.

$commonArgs = @(
    "--dataset", "CIFAR10",
    "--epochs", "50",
    "--batch-size", "128",
    "--num-posterior-samples", "1",
    "--seed", "42",
    "--learning-rate", "0.001",
    "--num-components", "64",
    "--spatial-grid-size", "8",
    "--codebook-structure", "spatial",
    "--categorical-prior", "pixelcnn",
    "--prior-hidden-channels", "32",
    "--prior-layers", "5",
    "--mutual-information-weight", "0.5",
    "--wake-codebook-estimator", "sampled",
    "--initialization", "random",
    "--recognition-architecture", "conv",
    "--recognition-conv-layers", "4",
    "--recognition-activation", "tanh",
    "--decoder-architecture", "conv",
    "--decoder-conv-layers", "3",
    "--decoder-activation", "tanh",
    "--num-mixtures", "5"
)

$experiments = @(
    [pscustomobject]@{
        Name = "gradient"
        UpdateArgs = @("--codebook-update", "gradient")
        CheckpointRoot = ".\runs\cifar10_rgb_m64_g8_depth4_3_tanh_bs128_mi0p5_gradient"
    },
    [pscustomobject]@{
        Name = "online-moments"
        UpdateArgs = @(
            "--codebook-update", "online-moments",
            "--online-moments-decay", "0.99",
            "--online-moments-min-effective-mass", "1.0",
            "--online-moments-variance-epsilon", "0.0001"
        )
        CheckpointRoot = ".\runs\cifar10_rgb_m64_g8_depth4_3_tanh_bs128_mi0p5_online"
    }
)

foreach ($experiment in $experiments) {
    if (Test-Path $experiment.CheckpointRoot) {
        throw "Checkpoint root already exists; refusing to overwrite: $($experiment.CheckpointRoot)"
    }

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Starting CIFAR-10 codebook update experiment: $($experiment.Name)"
    Write-Host "Checkpoint root: $($experiment.CheckpointRoot)"
    Write-Host "============================================================"

    $experimentArgs = $commonArgs + $experiment.UpdateArgs + @(
        "--checkpoint-root", $experiment.CheckpointRoot
    )

    & python -m statistical_wake_sleep.experiment @experimentArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment '$($experiment.Name)' failed with exit code $LASTEXITCODE."
    }
}

Write-Host ""
Write-Host "Both 50-epoch codebook-update experiments completed successfully."
