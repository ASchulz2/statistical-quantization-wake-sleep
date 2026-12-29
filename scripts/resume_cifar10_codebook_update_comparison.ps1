[CmdletBinding()]
param(
    [ValidateRange(1, 10000)]
    [int]$ExperimentDirectoryEpochBaseline = 50,

    [ValidateRange(1, 10000)]
    [int]$MinimumCompletedEpochs = 1,

    [ValidateRange(1, 10000)]
    [int]$TargetEpochs = 100,

    [ValidateRange(0, 2147483647)]
    [int]$Seed = 42,

    [int[]]$RecognitionConvChannels = @(32, 64, 128, 128),

    [int[]]$DecoderConvChannels = @(128, 128, 64, 32),

    [ValidateRange(0.0, 1.0)]
    [double]$HorizontalFlipProbability = 0.5,

    [ValidateRange(0, 31)]
    [int]$RandomCropPadding = 4,

    [ValidateRange(0.0, 1000000.0)]
    [double]$SleepMomentMatchingWeight = 1.0,

    [ValidateRange(0.0, 1000000.0)]
    [double]$SleepMomentMatchingVarianceWeight = 1.0
)

$ErrorActionPreference = "Stop"

if ($RecognitionConvChannels.Length -ne 4) {
    throw "RecognitionConvChannels must contain exactly four widths."
}

if ($DecoderConvChannels.Length -ne 4) {
    throw "DecoderConvChannels must contain exactly two widths."
}

foreach ($width in (@($RecognitionConvChannels) + @($DecoderConvChannels))) {
    if ($width -le 0) {
        throw "All convolutional channel widths must be positive integers."
    }
}

if (-not (Test-Path -LiteralPath ".\src\statistical_wake_sleep" -PathType Container)) {
    throw "Run this script from the repository root."
}

if ($TargetEpochs -lt $ExperimentDirectoryEpochBaseline) {
    throw "TargetEpochs must be greater than or equal to ExperimentDirectoryEpochBaseline."
}

if ($MinimumCompletedEpochs -gt $TargetEpochs) {
    throw "MinimumCompletedEpochs must be less than or equal to TargetEpochs."
}

$invariantCulture = [System.Globalization.CultureInfo]::InvariantCulture

$flipProbabilityText = $HorizontalFlipProbability.ToString("G17", $invariantCulture)
$momentWeightText = $SleepMomentMatchingWeight.ToString("G17", $invariantCulture)
$varianceWeightText = $SleepMomentMatchingVarianceWeight.ToString("G17", $invariantCulture)

$flipProbabilityTag = $HorizontalFlipProbability.ToString("G", $invariantCulture).Replace(".", "p")
$momentWeightTag = $SleepMomentMatchingWeight.ToString("G", $invariantCulture).Replace(".", "p")
$varianceWeightTag = $SleepMomentMatchingVarianceWeight.ToString("G", $invariantCulture).Replace(".", "p")

# Must match the fresh-run script's directory name, using the baseline epoch.
$recognitionChannelsTag = $RecognitionConvChannels -join "x"
$decoderChannelsTag = $DecoderConvChannels -join "x"
$experimentName = "cifar10_rgb_codebook_update_m256_g4_tanh_bs32_d128_warmup5_recch{0}_decch{1}_aug_hflip{2}_crop{3}_seed{4}_ep{5}_sleepmm{6}_var{7}" -f `
    $recognitionChannelsTag, $decoderChannelsTag, $flipProbabilityTag, $RandomCropPadding, $Seed, $ExperimentDirectoryEpochBaseline, $momentWeightTag, $varianceWeightTag

$experimentRoot = Join-Path ".\runs" $experimentName
$gradientRoot = Join-Path $experimentRoot "gradient"
$onlineMomentsRoot = Join-Path $experimentRoot "online_moments"

if (-not (Test-Path -LiteralPath $experimentRoot -PathType Container)) {
    throw "Experiment root not found: $experimentRoot"
}

$checkpointInspectionCode = @'
import sys
import torch

checkpoint = torch.load(
    sys.argv[1],
    map_location="cpu",
    weights_only=False,
)
completed_epochs = checkpoint.get("completed_epochs")
if not isinstance(completed_epochs, int):
    raise SystemExit("Checkpoint has no valid completed_epochs integer.")
print(completed_epochs)
'@

function Get-LatestCheckpoint {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CheckpointRoot
    )

    if (-not (Test-Path -LiteralPath $CheckpointRoot -PathType Container)) {
        throw "Checkpoint root not found: $CheckpointRoot"
    }

    $files = @(
        Get-ChildItem -LiteralPath $CheckpointRoot `
            -Filter "latest.pt" `
            -File `
            -Recurse
    )

    if ($files.Count -ne 1) {
        throw "Expected exactly one latest.pt below '$CheckpointRoot'; found $($files.Count)."
    }

    return $files[0]
}

function Get-CompletedEpochs {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CheckpointPath
    )

    $output = $script:checkpointInspectionCode | & python - $CheckpointPath
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect checkpoint: $CheckpointPath"
    }

    $epochText = [string]($output | Select-Object -Last 1)
    try {
        return [int]::Parse($epochText.Trim(), $invariantCulture)
    }
    catch {
        throw "Could not parse completed_epochs '$epochText' in '$CheckpointPath'."
    }
}

$commonArgs = @(
    "--dataset", "CIFAR10",
    "--data-dir", ".\data",
    "--epochs", $TargetEpochs.ToString($invariantCulture),
    "--batch-size", "32",
    "--validation-fraction", "0.2",
    "--num-posterior-samples", "1",
    "--seed", $Seed.ToString($invariantCulture),
    "--learning-rate", "0.001",
    "--num-components", "256",
    "--spatial-grid-size", "4",
    "--latent-dim", "128",
    "--warmup-epochs", "5",
    "--codebook-structure", "spatial",
    "--categorical-prior", "pixelcnn",
    "--prior-hidden-channels", "32",
    "--prior-layers", "4",
    "--mutual-information-weight", "0.5",
    "--wake-codebook-estimator", "posterior",
    "    "--recognition-architecture", "conv",
    "--recognition-conv-layers", "2",
    "--recognition-activation", "tanh",
    "--decoder-architecture", "conv",
    "--decoder-conv-layers", "1",
    "--decoder-activation", "tanh",
    "--num-mixtures", "1",
    "--sleep-component-sampling", "standard",
    "--sleep-moment-matching-weight", $momentWeightText,
    "--sleep-moment-matching-variance-weight", $varianceWeightText,
    "--horizontal-flip-probability", $flipProbabilityText,
    "--random-crop-padding", $RandomCropPadding.ToString($invariantCulture),
    "--resume"
)

$commonArgs += @("--recognition-conv-channels") + @(
    $RecognitionConvChannels | ForEach-Object { $_.ToString($invariantCulture) }
)
$commonArgs += @("--decoder-conv-channels") + @(
    $DecoderConvChannels | ForEach-Object { $_.ToString($invariantCulture) }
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

# Verify both checkpoints before starting either resumed run.
$verifiedExperiments = @()

Write-Host ""
Write-Host "============================================================"
Write-Host "CIFAR-10 gradient vs online-moments resume"
Write-Host "Experiment directory baseline: $ExperimentDirectoryEpochBaseline | Minimum checkpoint epoch: $MinimumCompletedEpochs | Target epochs: $TargetEpochs"
Write-Host "Seed: $Seed"
Write-Host "Model: M=256 | grid=4x4 | batch=128"
Write-Host "Recognition conv layers: 2 | Generator conv layers: 1"
Write-Host "Recognition conv channels: $($RecognitionConvChannels -join ', ')"
Write-Host "Decoder conv channels: $($DecoderConvChannels -join ', ')"
Write-Host "PixelCNN layers: 4 | Mixture components: 1"
Write-Host "Wake codebook estimator: posterior"
Write-Host "Horizontal flip probability: $flipProbabilityText"
Write-Host "Random reflection-crop padding: $RandomCropPadding"
Write-Host "Sleep moment-matching weight: $momentWeightText"
Write-Host "Sleep moment-matching variance weight: $varianceWeightText"
Write-Host "Experiment root: $experimentRoot"
Write-Host "============================================================"

foreach ($experiment in $experiments) {
    $latest = Get-LatestCheckpoint -CheckpointRoot $experiment.CheckpointRoot

    if ($latest.FullName -notmatch "_m256_g4") {
        throw "Checkpoint path does not identify the expected M=256, G=4 run: $($latest.FullName)"
    }

    $completedEpochs = Get-CompletedEpochs -CheckpointPath $latest.FullName

    if (
        $completedEpochs -lt $MinimumCompletedEpochs -or
        $completedEpochs -gt $TargetEpochs
    ) {
        throw (
            "Unexpected checkpoint epoch $completedEpochs for '$($experiment.Name)'. " +
            "Expected a value between $MinimumCompletedEpochs and $TargetEpochs. " +
            "Checkpoint: $($latest.FullName)"
        )
    }

    Write-Host ""
    Write-Host "Verified $($experiment.Name): epoch $completedEpochs"
    Write-Host "  $($latest.FullName)"

    $verifiedExperiments += [pscustomobject]@{
        Name = $experiment.Name
        UpdateArgs = $experiment.UpdateArgs
        CheckpointRoot = $experiment.CheckpointRoot
        CompletedEpochs = $completedEpochs
    }
}

foreach ($experiment in $verifiedExperiments) {
    if ($experiment.CompletedEpochs -eq $TargetEpochs) {
        Write-Host ""
        Write-Host "$($experiment.Name) already reached epoch $TargetEpochs; skipping."
        continue
    }

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "Resuming experiment: $($experiment.Name)"
    Write-Host "Starting from completed epoch: $($experiment.CompletedEpochs)"
    Write-Host "Target total epochs: $TargetEpochs"
    Write-Host "Checkpoint root: $($experiment.CheckpointRoot)"
    Write-Host "============================================================"

    $experimentArgs = @($commonArgs) + @($experiment.UpdateArgs) + @(
        "--checkpoint-root", $experiment.CheckpointRoot
    )

    & python -m statistical_wake_sleep.experiment @experimentArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Resumed experiment '$($experiment.Name)' failed with exit code $LASTEXITCODE."
    }

    $latest = Get-LatestCheckpoint -CheckpointRoot $experiment.CheckpointRoot
    $completedEpochs = Get-CompletedEpochs -CheckpointPath $latest.FullName

    if ($completedEpochs -ne $TargetEpochs) {
        throw (
            "Experiment '$($experiment.Name)' stopped at epoch $completedEpochs; " +
            "expected $TargetEpochs. Checkpoint: $($latest.FullName)"
        )
    }

    Write-Host "Verified $($experiment.Name): completed epoch $completedEpochs."
}

Write-Host ""
Write-Host "Both CIFAR-10 codebook-update runs are at target epoch $TargetEpochs."
Write-Host "Gradient checkpoints:       $gradientRoot"
Write-Host "Online-moments checkpoints: $onlineMomentsRoot"
