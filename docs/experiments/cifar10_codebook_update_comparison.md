# CIFAR-10 codebook-update comparison

## Purpose

Compare gradient-based Gaussian codebook optimization with responsibility-
weighted online-moment updates under the same native RGB generative model.
The primary pair isolates the codebook update strategy: both runs use the
same seed, data split, architecture, objective weights, batch size, epoch
count, and categorical prior.

Sleep moment matching is a separate optional recognition regularizer. The
baseline pair holds its outer weight at zero, so the comparison does not
confound the codebook update method with a new Sleep loss. Raw batch-level
moment errors are still recorded for diagnostics.

## Fixed configuration

| Setting | Value |
|---|---:|
| Dataset | CIFAR-10, native 32×32 RGB |
| Epochs | 50 per method by default |
| Batch size | 32 |
| Seed | 42 by default |
| Learning rate | 0.001 |
| Posterior samples | 1 |
| MI reward coefficient | 0.5 |
| Codebook components $M$ | 64 |
| Spatial grid | 8×8 (64 positions) |
| Recognition encoder | Three spatial scales with channel widths 32, 64, 128; tanh |
| Observation decoder | Three spatial scales with feature widths 128, 64, 32; tanh |
| Categorical prior | PixelCNN, 32 channels, 5 residual layers |
| Observation likelihood | RGB discretized mixture of logistics |
| Logistic mixtures per pixel | 5 |
| Wake codebook estimator | Sampled |
| Gaussian codebook latent dimension $d$ | 128, derived from the recognition bottleneck |
| Initialization | Standard parameter initialization followed by 5 reconstruction warm-up epochs |
| Sleep component sampling | Standard prior sampling |
| Sleep moment-matching outer weight | 0.0 for the baseline pair |
| Sleep moment-matching variance weight | 1.0 (inactive at outer weight 0) |
| Online-moment decay | 0.99 |
| Online-moment minimum effective mass | 1.0 |
| Online-moment variance epsilon | 0.0001 |

The gradient run updates codebook means and variances through the Wake
objective. The online-moments run updates them from the recognition
posterior's soft responsibilities and conditional Gaussian moments. The
online-moment hyperparameters are fixed in the runner. Other trainable
generative and recognition parameters are optimized through their
respective Wake and Sleep objectives in both conditions.

## Running

From the repository root with the project environment activated:

```powershell
.\scripts\run_cifar10_codebook_update_ablation.ps1
```

The parameterized runner executes the gradient and online-moments variants
sequentially and writes them to separate checkpoint directories. Its
defaults are 50 epochs, seed 42, Sleep moment-matching outer weight 0.0,
and variance weight 1.0. The output directory encodes the seed, epoch count,
and both Sleep moment-matching weights. Both destinations are checked before
either run starts; existing results are never overwritten.

To run a matched pair with the Sleep moment-matching objective enabled, pass
the same positive `-SleepMomentMatchingWeight` value to the runner for both
codebook-update modes. Select that value in a separate pilot and keep the
variance weight fixed. This creates a separate output root, allowing the
baseline and positive-weight pairs to be compared without overwriting one
another. Do not use `--resume` for these fresh comparisons.

A single seed is an exploratory comparison. For thesis-level conclusions,
repeat the matched pair with additional seeds and report between-seed
variation rather than relying on one training trajectory.

## Comparison protocol

Record and compare the following quantities for each method:

1. Best and final validation reconstruction NLL (nats/image), including the
   epoch at which the best value occurred.
2. Validation Wake loss and its trajectory.
3. Summed position-wise mutual information, aggregate posterior perplexity,
   and hard component utilization.
4. PixelCNN joint categorical NLL (nats/map).
5. Codebook variance minimum/mean/maximum and soft commitment MSE.
6. Raw Sleep moment-matching mean and variance errors from `history.json`.
   In the baseline these are diagnostic only; at a positive outer weight
   they also contribute to the recognition optimization objective.
7. Runtime per epoch and total training-plus-validation runtime.
8. Reconstructions and ancestral RGB generations from the best-Wake and
   best-MI checkpoints.

The same initialization seed makes the initial conditions reproducible,
but the optimization trajectories are expected to diverge once the
codebook update rules differ. Do not compare only hard utilization: assess
it together with posterior perplexity, mutual information, categorical
prior NLL, and reconstruction NLL.

Each method writes its own `history.json`, checkpoints, plots, and
diagnostic CSV files beneath its checkpoint root. The history records the
configured objective weights, separate raw moment-matching terms, and the
generative and recognition objective totals.

## Interpretation

The zero Sleep moment-matching-weight pair answers the narrow question of how gradient-based and
online-moment codebook updates compare under a fixed training objective.
A positive-weight repeat adds a second experimental factor and tests
whether the Sleep moment-matching penalty interacts with the codebook update
strategy. Keep these questions separate when interpreting results; a
single positive-weight comparison cannot distinguish the main effect of the
codebook update rule from its interaction with the auxiliary Sleep loss.
