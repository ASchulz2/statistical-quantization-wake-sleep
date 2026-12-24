$ErrorActionPreference = "Stop"

# Run from the repository root with the project environment activated.
# Both variants share the same data split, architecture, PixelCNN prior, and seed.
# Only the Gaussian codebook update strategy differs.

$experimentRoot = ".\runs\fashion_mnist_pixelcnn_comparison_seed42"
$gradientRoot = Join-Path $experimentRoot "gradient"
$onlineMomentsRoot = Join-Path $experimentRoot "online_moments"

if (Test-Path $experimentRoot) {
    throw "Experiment path already exists: $experimentRoot. Choose a new experimentRoot before rerunning."
}

$commonArgs = @(
    "--dataset", "FashionMNIST",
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

Write-Host "`n========== Fashion-MNIST PixelCNN: gradient codebook =========="
$gradientArgs = $commonArgs + @(
    "--codebook-update", "gradient",
    "--checkpoint-root", $gradientRoot
)
& python -m statistical_wake_sleep.experiment @gradientArgs
if ($LASTEXITCODE -ne 0) {
    throw "Gradient-based Fashion-MNIST PixelCNN experiment failed with exit code $LASTEXITCODE."
}

Write-Host "`n========== Fashion-MNIST PixelCNN: online-moments codebook =========="
$onlineMomentsArgs = $commonArgs + @(
    "--codebook-update", "online-moments",
    "--online-moments-decay", "0.99",
    "--online-moments-min-effective-mass", "1.0",
    "--online-moments-variance-epsilon", "0.0001",
    "--checkpoint-root", $onlineMomentsRoot
)
& python -m statistical_wake_sleep.experiment @onlineMomentsArgs
if ($LASTEXITCODE -ne 0) {
    throw "Online-moments Fashion-MNIST PixelCNN experiment failed with exit code $LASTEXITCODE."
}

Write-Host "`nBoth Fashion-MNIST PixelCNN runs completed."
Write-Host "Gradient checkpoints:       $gradientRoot"
Write-Host "Online-moments checkpoints: $onlineMomentsRoot"
