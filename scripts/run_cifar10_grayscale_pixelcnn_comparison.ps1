$ErrorActionPreference = "Stop"

# Run from the repository root with the project environment activated.
# CIFAR-10 is converted from RGB to grayscale, resized to 28x28, and
# dynamically/fixed Bernoulli-binarized by the shared data loader.
# Both variants share the same data split, architecture, PixelCNN prior, and seed.
# Only the Gaussian codebook update strategy differs.

$experimentRoot = ".\runs\cifar10_grayscale_pixelcnn_comparison_seed42"
$gradientRoot = Join-Path $experimentRoot "gradient"
$onlineMomentsRoot = Join-Path $experimentRoot "online_moments"

if (Test-Path $experimentRoot) {
    throw "Experiment path already exists: $experimentRoot. Choose a new experimentRoot before rerunning."
}

$commonArgs = @(
    "--dataset", "CIFAR10",
    "--data-dir", ".\data",
    "--epochs", "50",
    "--seed", "42",
    "--batch-size", "128",
    "--validation-fraction", "0.2",
    "--num-components", "49",
    "--codebook-structure", "spatial",
    "--recognition-architecture", "conv",
    "--decoder-architecture", "conv",
    "--recognition-activation", "tanh",
    "--decoder-activation", "tanh",
    "--categorical-prior", "pixelcnn",
    "--prior-hidden-channels", "16",
    "--prior-layers", "5",
    "--mutual-information-weight", "0.5",
    "--wake-codebook-estimator", "analytic",
    "--sleep-component-sampling", "standard"
)

Write-Host "========== Grayscale CIFAR-10 PixelCNN: gradient codebook =========="
$gradientArgs = $commonArgs + @(
    "--codebook-update", "gradient",
    "--checkpoint-root", $gradientRoot
)
& python -m statistical_wake_sleep.experiment @gradientArgs
if ($LASTEXITCODE -ne 0) {
    throw "Gradient-based grayscale CIFAR-10 PixelCNN experiment failed with exit code $LASTEXITCODE."
}

Write-Host "========== Grayscale CIFAR-10 PixelCNN: online-moments codebook =========="
$onlineMomentsArgs = $commonArgs + @(
    "--codebook-update", "online-moments",
    "--online-moments-decay", "0.99",
    "--online-moments-min-effective-mass", "1.0",
    "--online-moments-variance-epsilon", "0.0001",
    "--checkpoint-root", $onlineMomentsRoot
)
& python -m statistical_wake_sleep.experiment @onlineMomentsArgs
if ($LASTEXITCODE -ne 0) {
    throw "Online-moments grayscale CIFAR-10 PixelCNN experiment failed with exit code $LASTEXITCODE."
}

Write-Host "Both grayscale CIFAR-10 PixelCNN runs completed."
Write-Host "Gradient checkpoints:       $gradientRoot"
Write-Host "Online-moments checkpoints: $onlineMomentsRoot"
