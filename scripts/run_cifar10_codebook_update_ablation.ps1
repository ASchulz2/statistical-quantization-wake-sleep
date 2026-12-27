[CmdletBinding()]
param(
    [ValidateRange(1, 10000)]
    [int]$Epochs = 50,

    [int]$Seed = 42,

    [ValidateRange(0.0, 1000000.0)]
    [double]$SleepMomentMatchingWeight = 0.0,

    [ValidateRange(0.0, 1000000.0)]
    [double]$SleepMomentMatchingVarianceWeight = 1.0
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\src\statistical_wake_sleep")) {
    throw "Run this script from the repository root."
}

$invariantCulture = [System.Globalization.CultureInfo]::InvariantCulture
$momentWeightText = $SleepMomentMatchingWeight.ToString("G17", $invariantCulture)
$varianceWeightText = $SleepMomentMatchingVarianceWeight.ToString("G17", $invariantCulture)
$momentWeightTag = $SleepMomentMatchingWeight.ToString("0.####", $invariantCulture).Replace(".", "p")
$varianceWeightTag = $SleepMomentMatchingVarianceWeight.ToString("0.####", $invariantCulture).Replace(".", "p")

$experimentName = "cifar10_rgb_codebook_update_m64_g8_tanh_bs128_seed{0}_ep{1}_sleepmm{2}_var{3}" -f $Seed, $Epochs, $momentWeightTag, $varianceWeightTag
$experimentRoot = Join-Path ".\runs" $experimentName
$gradientRoot = Join-Path $experimentRoot "gradient"
$onlineMomentsRoot = Join-Path $experimentRoot "online_moments"

# Preflight both destinations before starting either run.
foreach ($checkpointRoot in @($gradientRoot, $onlineMomentsRoot)) {
    if (Test-Path $checkpointRoot) {
        throw "Checkpoint root already exists; refusing to overwrite: $checkpointRoot"
    }
}

$commonArgs = @(
    "--dataset", "CIFAR10",
    "--data-dir", ".\data",
    "--epochs", $Epochs.ToString($invariantCulture),
    "--batch-size", "128",
    "--validation-fraction", "0.2",
    "--num-posterior-samples", "1",
    "--seed", $Seed.ToString($invariantCulture),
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
    "--num-mixtures", "5",
    "--sleep-component-sampling", "standard",
    "--sleep-moment-matching-weight", $momentWeightText,
    "--sleep-moment-matching-variance-weight", $varianceWeightText
)

$experiments = @(
    [pscustomobject]@{
        Name = "gradient"
        UpdateArgs = @("--codebook-update", "gradient")
        CheckpointRoot = $gradientRoot
    },
    [pscustomobject]@{
        Name = "online-moments"
        UpdateArgs = @(
            "--codebook-update", "online-moments",
            "--online-moments-decay", "0.99",
            "--online-moments-min-effective-mass", "1.0",
            "--online-moments-variance-epsilon", "0.0001"
        )
        CheckpointRoot = $onlineMomentsRoot
    }
)

Write-Host ""
Write-Host "============================================================"
Write-Host "CIFAR-10 gradient vs online-moments codebook comparison"
Write-Host "Epochs: $Epochs | Seed: $Seed | Sleep MM weight: $momentWeightText"
Write-Host "Variance weight: $varianceWeightText"
Write-Host "Output root: $experimentRoot"
Write-Host "============================================================"

foreach ($experiment in $experiments) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Starting codebook update experiment: $($experiment.Name)"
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
Write-Host "Both CIFAR-10 codebook-update experiments completed successfully."
Write-Host "Gradient checkpoints:       $gradientRoot"
Write-Host "Online-moments checkpoints: $onlineMomentsRoot"
