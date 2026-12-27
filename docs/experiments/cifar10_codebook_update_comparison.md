# CIFAR-10 codebook-update comparison

## Purpose

Compare gradient-based Gaussian codebook optimization with responsibility-
weighted online-moment updates under the same RGB generative model.

The comparison is intentionally limited to the codebook update method. Both
runs use the same initialization seed, data split, architecture, objective,
batch size, number of epochs, and categorical prior.

## Fixed configuration

| Setting | Value |
|---|---:|
| Dataset | CIFAR-10, native 32×32 RGB |
| Epochs | 50 per method |
| Batch size | 128 |
| Seed | 42 |
| MI reward coefficient | 0.5 |
| Codebook components $M$ | 64 |
| Spatial grid | 8×8 (64 positions) |
| Recognition encoder | 4 convolutional layers, tanh |
| Observation decoder | 3 hidden convolutional blocks, tanh |
| Categorical prior | PixelCNN, 32 channels, 5 residual layers |
| Observation likelihood | RGB discretized mixture of logistics |
| Logistic mixtures per pixel | 5 |
| Wake codebook estimator | Sampled |
| Initialization | Random |

The gradient run updates codebook means and variances through the Wake
objective. The online-moments run updates them from the recognition posterior's
soft responsibilities and conditional Gaussian moments. All other trainable
generative and recognition parameters remain optimized by their respective
Wake and Sleep objectives in both conditions.

## Running

From the repository root with the project environment activated:

```powershell
.scriptsun_cifar10_codebook_update_comparison.ps1
```

The script executes the two experiments sequentially and uses separate
checkpoint roots. It refuses to overwrite a root that already exists. The
experiments are fresh runs; do not add `--resume`.

## Comparison protocol

Use the following as primary comparison quantities:

1. Best and final validation reconstruction NLL (nats/image), including the
   epoch at which the best value occurred.
2. Validation Wake loss and its trajectory.
3. Summed position-wise mutual information, aggregate posterior perplexity,
   and hard component utilization.
4. PixelCNN joint categorical NLL (nats/map).
5. Codebook variance minimum/mean/maximum and soft commitment MSE.
6. Runtime per epoch and total training-plus-validation runtime.
7. Reconstructions and ancestral RGB generations from the best-Wake and
   best-MI checkpoints.

The same initialization seed makes the initial conditions reproducible, but
the optimization trajectories are expected to diverge once the codebook
update rules differ. Do not compare only hard utilization: assess it together
with posterior perplexity, mutual information, and reconstruction NLL.

Each experiment writes its own `history.json`, checkpoints, plots, and
diagnostic CSV files beneath its checkpoint root.
