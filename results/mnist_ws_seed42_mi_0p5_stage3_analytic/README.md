# Stage 3 — Analytical Wake Codebook Estimator

## Configuration

- Dataset: MNIST (48,000 training / 12,000 validation)
- Random seed: 42
- Components: 32
- Latent dimension: 2
- Batch size: 128
- Learning rate: 1e-3
- Training epochs: 20
- Categorical prior: learned
- Mutual-information weight: 0.5
- Wake codebook estimator: analytic

## Initialization

Initialized from the same Stage 2 best-validation-MI checkpoint
(epoch 19) as the sampled control. Model parameters were restored;
fresh optimizers were constructed for Stage 3.

## Results

| Metric | Value |
|---|---:|
| Best validation Wake epoch | 12 |
| Best validation Wake loss | 183.406728 |
| Final validation Wake loss | 192.358261 |
| Final reconstruction NLL | 172.384546 |
| Best validation MI epoch | 13 |
| Best validation MI | 3.395580 nats |
| Final aggregate posterior perplexity | 31.41 |
| Final hard component utilization | 32/32 |
| Codebook variance min / mean / max | 14.5861 / 24.4340 / 40.5137 |

## Method

The statistical codebook contribution is evaluated analytically
by taking the expectation over categorical responsibilities and
conditional Gaussian recognition distributions.

The categorical-prior and decoder contributions remain sampled.
The Sleep objective and mutual-information regularization remain
unchanged.

This removes posterior sampling noise from the codebook
contribution, but does not make the complete Wake objective
deterministic.

## Archived artifacts

- `history.json`: experiment configuration and epoch history
- `diagnostics/`: validation component-digit contingency tables
- `plots/`: training, validation, codebook, reconstruction,
  and generation diagnostics

Model checkpoints remain in the local Git-ignored `checkpoints/`
directory.
