$ErrorActionPreference = "Stop"

# Run from the repository root with the project environment activated.
# Continue the two existing 50-epoch CIFAR-10 experiments to a total of
# 100 epochs. The original checkpoint roots and scientific settings are kept.
# This script is safe to rerun after an interruption: completed runs are skipped.

$experimentRoot = ".\runs\cifar10_grayscale_pixelcnn_comparison_seed42"
$gradientRoot = Join-Path $experimentRoot "gradient"
$onlineMomentsRoot = Join-Path $experimentRoot "online_moments"
$targetEpochs = 100
$minimumStartEpochs = 50

$commonArgs = @(
    "--dataset", "CIFAR10",
    "--data-dir", ".\data",
    "--epochs", "$targetEpochs",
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

function Get-CompletedEpochs {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CheckpointRoot,
        [Parameter(Mandatory = $true)]
        [string]$RunName
    )

    if (-not (Test-Path -LiteralPath $CheckpointRoot -PathType Container)) {
        throw "$RunName checkpoint root does not exist: $CheckpointRoot"
    }

    $latestFiles = @(Get-ChildItem -LiteralPath $CheckpointRoot -Filter "latest.pt" -File -Recurse)
    if ($latestFiles.Count -ne 1) {
        throw "Expected exactly one latest.pt under $CheckpointRoot for $RunName; found $($latestFiles.Count)."
    }

    $epochOutput = & python -c "import sys, torch; state = torch.load(sys.argv[1], map_location='cpu', weights_only=True); print(state['completed_epochs'])" $latestFiles[0].FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Could not read the $RunName checkpoint epoch count."
    }

    try {
        return [int]($epochOutput | Select-Object -Last 1)
    }
    catch {
        throw "The $RunName checkpoint returned an invalid completed epoch count: $epochOutput"
    }
}

function Continue-Experiment {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RunName,
        [Parameter(Mandatory = $true)]
        [string]$CheckpointRoot,
        [Parameter(Mandatory = $true)]
        [ValidateSet("gradient", "online-moments")]
        [string]$CodebookUpdate,
        [string[]]$AdditionalArgs = @()
    )

    $completedEpochs = Get-CompletedEpochs -CheckpointRoot $CheckpointRoot -RunName $RunName
    if ($completedEpochs -lt $minimumStartEpochs -or $completedEpochs -gt $targetEpochs) {
        throw "$RunName has $completedEpochs completed epochs; expected between $minimumStartEpochs and $targetEpochs."
    }

    if ($completedEpochs -eq $targetEpochs) {
        Write-Host "$RunName already reached $targetEpochs epochs. Skipping."
        return
    }

    Write-Host ""
    Write-Host "========== ${RunName}: resuming from epoch $completedEpochs to $targetEpochs =========="

    $runArgs = $commonArgs + @("--resume", "--codebook-update", $CodebookUpdate) + $AdditionalArgs + @("--checkpoint-root", $CheckpointRoot)
    & python -m statistical_wake_sleep.experiment @runArgs

    if ($LASTEXITCODE -ne 0) {
        throw "$RunName continuation failed with exit code $LASTEXITCODE."
    }

    $finalEpochs = Get-CompletedEpochs -CheckpointRoot $CheckpointRoot -RunName $RunName
    if ($finalEpochs -ne $targetEpochs) {
        throw "$RunName stopped at epoch $finalEpochs instead of the requested target of $targetEpochs."
    }

    Write-Host "$RunName successfully reached epoch $finalEpochs."
}

Continue-Experiment -RunName "CIFAR-10 PixelCNN (gradient codebook)" -CheckpointRoot $gradientRoot -CodebookUpdate "gradient"

Continue-Experiment -RunName "CIFAR-10 PixelCNN (online-moments codebook)" -CheckpointRoot $onlineMomentsRoot -CodebookUpdate "online-moments" -AdditionalArgs @(
    "--online-moments-decay", "0.99",
    "--online-moments-min-effective-mass", "1.0",
    "--online-moments-variance-epsilon", "0.0001"
)

Write-Host ""
Write-Host "Both CIFAR-10 PixelCNN experiments have reached the 100-epoch target."
Write-Host "Gradient checkpoints:       $gradientRoot"
Write-Host "Online-moments checkpoints: $onlineMomentsRoot"
